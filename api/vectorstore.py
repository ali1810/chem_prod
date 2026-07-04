"""
vectorstore.py — OpenSearch vector store with HNSW + BM25 hybrid retrieval

Why OpenSearch over FAISS:
  - PERSISTENT: vectors survive restarts (FAISS is in-memory only)
  - HYBRID: combines dense HNSW + sparse BM25 in one system
  - SCALABLE: handles billions of vectors
  - ELSEVIER STACK: already used in Reaxys/Embase production

Index structure:
  - knn_vector field  → HNSW index for dense semantic search
  - text field        → BM25 index for exact keyword search
  - keyword fields    → filtering by doc_id, source, title

HNSW parameters:
  - m=16: connections per node (higher = more accurate, more memory)
  - ef_construction=128: nodes visited during index build
  - ef_search=100: nodes visited during search
"""
import os
import uuid
from typing import Optional
from loguru import logger
from opensearchpy import OpenSearch, RequestsHttpConnection, NotFoundError

INDEX_NAME = os.environ.get("INDEX_NAME", "chemrag")
DIM        = 768  # ChemBERT dimension


def get_client() -> OpenSearch:
    """
    Create OpenSearch client.
    Supports two modes:
    1. BONSAI_URL  = https://user:pass@host.bonsai.io  (cloud)
    2. OPENSEARCH_HOST + PORT + USER + PASS             (local)
    """
    bonsai_url = os.environ.get("BONSAI_URL", "")

    if bonsai_url:
        # Parse Bonsai URL: https://user:pass@host.bonsai.io
        from urllib.parse import urlparse
        parsed = urlparse(bonsai_url)
        return OpenSearch(
            hosts=[{"host": parsed.hostname, "port": parsed.port or 443}],
            http_auth=(parsed.username, parsed.password),
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            timeout=30,
        )
    else:
        # Local Docker OpenSearch
        host = os.environ.get("OPENSEARCH_HOST", "localhost")
        port = int(os.environ.get("OPENSEARCH_PORT", 9200))
        user = os.environ.get("OPENSEARCH_USER", "admin")
        pwd  = os.environ.get("OPENSEARCH_PASS", "ChemRAG@1234!")
        return OpenSearch(
            hosts=[{"host": host, "port": port}],
            http_auth=(user, pwd),
            use_ssl=False,
            verify_certs=False,
            connection_class=RequestsHttpConnection,
            timeout=30,
        )


def create_index(client: OpenSearch, force_recreate: bool = False) -> None:
    """
    Create OpenSearch index with HNSW vector field + BM25 text field.

    This gives us hybrid retrieval:
    - knn_vector: HNSW for semantic similarity search
    - text:       BM25 for exact keyword matching
    """
    if force_recreate and client.indices.exists(index=INDEX_NAME):
        client.indices.delete(index=INDEX_NAME)
        logger.info("Deleted existing index: {}", INDEX_NAME)

    if client.indices.exists(index=INDEX_NAME):
        logger.info("Index already exists: {}", INDEX_NAME)
        return

    mapping = {
        "settings": {
            "index": {
                "knn": True,
                "knn.algo_param.ef_search": 100,
                "number_of_shards":   1,
                "number_of_replicas": 0,
            }
        },
        "mappings": {
            "properties": {
                # HNSW vector index for dense search
                "embedding": {
                    "type":      "knn_vector",
                    "dimension": DIM,
                    "method": {
                        "name":       "hnsw",
                        "space_type": "cosinesimil",
                        "engine":     "nmslib",
                        "parameters": {
                            "ef_construction": 128,
                            "m":               16,
                        }
                    }
                },
                # BM25 text index for sparse search
                "text":      {"type": "text",    "analyzer": "english"},
                "title":     {"type": "text",    "analyzer": "english",
                              "fields": {"keyword": {"type": "keyword"}}},
                # Keyword fields for filtering
                "source":    {"type": "keyword"},
                "doc_id":    {"type": "keyword"},
                "chunk_idx": {"type": "integer"},
            }
        }
    }

    client.indices.create(index=INDEX_NAME, body=mapping)
    logger.info("Created index: {} with HNSW(m=16, ef=128) + BM25", INDEX_NAME)


def index_chunks(
    client: OpenSearch,
    chunks: list[str],
    embeddings: list[list[float]],
    doc_id: str,
    title: str,
    source: str,
) -> int:
    """Index chunks with their ChemBERT embeddings into OpenSearch."""
    indexed = 0
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        doc = {
            "doc_id":    doc_id,
            "title":     title,
            "source":    source,
            "text":      chunk,
            "chunk_idx": i,
            "embedding": emb,
        }
        client.index(
            index=INDEX_NAME,
            id=str(uuid.uuid4()),
            body=doc,
        )
        indexed += 1

    client.indices.refresh(index=INDEX_NAME)
    logger.info("Indexed {} chunks for '{}'", indexed, title)
    return indexed


def dense_search(
    client: OpenSearch,
    query_vec: list[float],
    top_k: int = 10,
) -> list[tuple[dict, float]]:
    """
    Pure HNSW vector search — finds semantically similar chunks.
    Good for: concepts, meaning, related topics.
    """
    response = client.search(
        index=INDEX_NAME,
        body={
            "size": top_k,
            "query": {"knn": {"embedding": {"vector": query_vec, "k": top_k}}},
            "_source": ["doc_id", "title", "source", "text", "chunk_idx"],
        }
    )
    return [
        (hit["_source"], hit["_score"])
        for hit in response["hits"]["hits"]
    ]


def sparse_search(
    client: OpenSearch,
    query: str,
    top_k: int = 10,
) -> list[tuple[dict, float]]:
    """
    Pure BM25 keyword search — finds exact keyword matches.
    Good for: chemical names, SMILES strings, CAS numbers.
    """
    response = client.search(
        index=INDEX_NAME,
        body={
            "size": top_k,
            "query": {
                "multi_match": {
                    "query":  query,
                    "fields": ["text^2", "title"],
                    "type":   "best_fields",
                }
            },
            "_source": ["doc_id", "title", "source", "text", "chunk_idx"],
        }
    )
    return [
        (hit["_source"], hit["_score"])
        for hit in response["hits"]["hits"]
    ]


def hybrid_search(
    client: OpenSearch,
    query: str,
    query_vec: list[float],
    top_k: int = 5,
    dense_weight: float = 0.6,
    sparse_weight: float = 0.4,
) -> list[tuple[dict, float]]:
    """
    Hybrid retrieval: HNSW dense + BM25 sparse combined.

    Why hybrid for chemistry:
    - Dense: "lipophilicity" matches "LogP" even without exact word
    - Sparse: "ibuprofen" must match "ibuprofen" exactly
    - Combined: best of both worlds for chemistry queries

    Scoring:
    - Normalise dense and sparse scores to 0-1 range
    - Weighted combination: 0.6 * dense + 0.4 * sparse
    - Sort by combined score, deduplicate by doc_id
    """
    dense_results  = dense_search(client, query_vec, top_k=top_k * 2)
    sparse_results = sparse_search(client, query,    top_k=top_k * 2)

    def normalise(results: list[tuple[dict, float]]) -> dict[str, tuple[dict, float]]:
        if not results:
            return {}
        scores  = [s for _, s in results]
        min_s   = min(scores)
        max_s   = max(scores)
        denom   = max_s - min_s if max_s != min_s else 1.0
        return {
            r["text"][:80]: (r, (s - min_s) / denom)
            for r, s in results
        }

    dense_norm  = normalise(dense_results)
    sparse_norm = normalise(sparse_results)
    all_keys    = set(dense_norm) | set(sparse_norm)

    combined = {}
    for key in all_keys:
        d_chunk, d_score = dense_norm.get(key,  (None, 0.0))
        s_chunk, s_score = sparse_norm.get(key, (None, 0.0))
        chunk        = d_chunk or s_chunk
        hybrid_score = dense_weight * d_score + sparse_weight * s_score
        combined[key] = (chunk, hybrid_score)

    ranked = sorted(combined.values(), key=lambda x: x[1], reverse=True)

    results, seen = [], set()
    for chunk, score in ranked:
        if chunk and chunk["doc_id"] not in seen:
            seen.add(chunk["doc_id"])
            results.append((chunk, round(score, 4)))
        if len(results) >= top_k:
            break

    return results


def count_chunks(client: OpenSearch) -> int:
    """Return total number of indexed chunks."""
    try:
        return client.count(index=INDEX_NAME)["count"]
    except Exception:
        return 0


def get_documents(client: OpenSearch) -> list[dict]:
    """Return document-level summaries."""
    try:
        response = client.search(
            index=INDEX_NAME,
            body={
                "size": 0,
                "aggs": {
                    "by_doc": {
                        "terms": {"field": "doc_id", "size": 1000},
                        "aggs": {
                            "title":   {"terms":     {"field": "title.keyword", "size": 1}},
                            "source":  {"terms":     {"field": "source",        "size": 1}},
                            "n_chunks":{"value_count":{"field": "chunk_idx"}},
                        }
                    }
                }
            }
        )
        docs = []
        for bucket in response["aggregations"]["by_doc"]["buckets"]:
            docs.append({
                "doc_id":      bucket["key"],
                "title":       bucket["title"]["buckets"][0]["key"] if bucket["title"]["buckets"] else "Unknown",
                "source":      bucket["source"]["buckets"][0]["key"] if bucket["source"]["buckets"] else "",
                "chunk_count": bucket["doc_count"],
            })
        return docs
    except Exception:
        return []


def doc_ids(client: OpenSearch) -> set[str]:
    """Return set of all ingested document IDs."""
    try:
        response = client.search(
            index=INDEX_NAME,
            body={"size": 0, "aggs": {"ids": {"terms": {"field": "doc_id", "size": 10000}}}}
        )
        return {b["key"] for b in response["aggregations"]["ids"]["buckets"]}
    except Exception:
        return set()
