"""
rag.py — Production RAG pipeline

Full pipeline:
  Query
    → ChemBERT embed (HuggingFace API)
    → Hybrid search (HNSW dense + BM25 sparse, OpenSearch)
    → Context assembly + prompt engineering
    → Groq LLM generation (grounded)
    → Return answer + cited sources + scores
"""
import os
import re
import uuid
import requests
from loguru import logger

from embedder    import embed, embed_query
from vectorstore import (
    get_client, create_index, index_chunks,
    hybrid_search, count_chunks, get_documents, doc_ids
)

GROQ_KEY   = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.1-8b-instant"
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE",   150))
OVERLAP    = int(os.environ.get("CHUNK_OVERLAP", 20))
TOP_K      = int(os.environ.get("TOP_K",          5))
D_WEIGHT   = float(os.environ.get("DENSE_WEIGHT",  0.6))
S_WEIGHT   = float(os.environ.get("SPARSE_WEIGHT", 0.4))

SYSTEM_PROMPT = """You are ChemRAG, an expert chemistry research assistant.

CRITICAL RULES:
1. Answer ONLY from the provided context documents.
2. If context is insufficient, say so clearly — do not guess.
3. Always cite which document your answer comes from.
4. Do not invent chemical facts, reaction conditions, or property values.
5. Be precise and scientific in language.
"""


# ── Chunking ──────────────────────────────────────────────────────────────────
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Split text into overlapping word-count chunks."""
    words  = text.split()
    chunks = []
    start  = 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += size - overlap
    return chunks


# ── Ingest ────────────────────────────────────────────────────────────────────
def ingest_document(
    title:    str,
    text:     str,
    source:   str,
    doc_id:   str | None = None,
) -> dict:
    """
    Full ingestion pipeline:
    1. Chunk text
    2. Embed with ChemBERT
    3. Index in OpenSearch (HNSW + BM25)
    """
    client = get_client()
    create_index(client)

    doc_id = doc_id or f"doc_{uuid.uuid4().hex[:8]}"

    # Skip if already indexed
    existing = doc_ids(client)
    if doc_id in existing:
        logger.info("Already indexed, skipping: {}", title)
        return {"doc_id": doc_id, "chunks": 0, "status": "already_indexed"}

    # Chunk
    chunks = chunk_text(text)
    if not chunks:
        return {"doc_id": doc_id, "chunks": 0, "status": "empty"}

    # Embed with ChemBERT
    logger.info("Embedding {} chunks with ChemBERT for '{}'", len(chunks), title)
    embeddings = embed(chunks)

    # Index in OpenSearch
    n = index_chunks(client, chunks, embeddings, doc_id, title, source)

    return {
        "doc_id":       doc_id,
        "chunks":       n,
        "total_chunks": count_chunks(client),
        "status":       "ingested",
    }


# ── Query ─────────────────────────────────────────────────────────────────────
def query_rag(question: str, top_k: int = TOP_K) -> dict:
    """
    Full RAG query pipeline:
    1. Embed query with ChemBERT
    2. Hybrid search (HNSW + BM25)
    3. Assemble context
    4. Generate grounded answer with Groq
    """
    client = get_client()

    if count_chunks(client) == 0:
        return {
            "question":        question,
            "answer":          "No documents ingested. Please ingest chemistry documents first.",
            "sources":         [],
            "retrieval_count": 0,
            "grounded":        False,
            "retrieval_type":  "hybrid",
        }

    # Embed query with ChemBERT
    logger.info("Embedding query: {}", question[:60])
    query_vec = embed_query(question)

    # Hybrid search: HNSW dense + BM25 sparse
    logger.info("Searching OpenSearch with hybrid retrieval")
    retrieved = hybrid_search(
        client, question, query_vec,
        top_k=top_k, dense_weight=D_WEIGHT, sparse_weight=S_WEIGHT
    )

    if not retrieved:
        return {
            "question":        question,
            "answer":          "No relevant documents found for your question.",
            "sources":         [],
            "retrieval_count": 0,
            "grounded":        False,
            "retrieval_type":  "hybrid",
        }

    # Assemble context
    context = "\n\n".join(
        f"[Document {i+1}: {c['title']}]\n{c['text']}\n(Source: {c['source']})"
        for i, (c, _) in enumerate(retrieved)
    )
    prompt = (
        f"Context:\n{context}\n\n"
        f"---\n"
        f"Question: {question}\n\n"
        f"Answer based only on the context above. Cite document titles."
    )

    # Generate with Groq
    answer = _generate(prompt)

    # Build sources
    sources, seen = [], set()
    for chunk, score in retrieved:
        if chunk["doc_id"] not in seen:
            seen.add(chunk["doc_id"])
            sources.append({
                "title":   chunk["title"],
                "source":  chunk["source"],
                "excerpt": chunk["text"][:300] + "...",
                "score":   score,
            })

    return {
        "question":        question,
        "answer":          answer,
        "sources":         sources,
        "retrieval_count": len(retrieved),
        "grounded":        True,
        "retrieval_type":  "hybrid (HNSW + BM25)",
    }


def _generate(prompt: str) -> str:
    """Call Groq LLM for answer generation."""
    if not GROQ_KEY:
        return "No GROQ_API_KEY set. Add it to your .env file."
    try:
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_KEY}",
                     "Content-Type":  "application/json"},
            json={
                "model":       GROQ_MODEL,
                "temperature": 0.1,
                "max_tokens":  600,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
            },
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        logger.error("Groq generation failed: {}", e)
        return f"Generation error: {e}"
