"""
main.py — ChemRAG Production FastAPI Backend

Endpoints:
  POST /ingest       — ingest a document
  POST /ingest/samples — ingest built-in chemistry documents
  POST /query        — RAG query
  GET  /documents    — list all ingested documents
  GET  /health       — health check
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from loguru import logger

from rag         import ingest_document, query_rag
from vectorstore import get_client, create_index, count_chunks, get_documents


# ── Sample documents ──────────────────────────────────────────────────────────
SAMPLES = [
    {
        "doc_id": "sample_solubility",
        "title":  "Aqueous Solubility in Drug Discovery",
        "source": "ChemRAG Demo",
        "text":   """Aqueous solubility is one of the most critical physicochemical properties
in drug discovery. Poor solubility causes 40 percent of new chemical entities to fail.
Aqueous solubility is defined as the maximum amount dissolved in water at given temperature
and pH expressed as LogS or mg per mL. Factors affecting solubility include lipophilicity
LogP hydrogen bonding capacity molecular weight and polar surface area PSA. Lipinski rule
of five states molecular weight under 500 Da LogP under 5 hydrogen bond donors under 5
acceptors under 10. High LogP means high lipophilicity and poor water solubility. Machine
learning models using ChemBERT and MPNN architectures predict solubility with RMSE below
1 log unit. The ESOL model by Delaney uses linear regression on LogP molecular weight and
rotatable bonds. Temperature and pH affect ionisable compounds via Henderson Hasselbalch.
PubChem and ChEMBL provide large training datasets for solubility prediction models.""",
    },
    {
        "doc_id": "sample_retrosynthesis",
        "title":  "Retrosynthesis and Computer Aided Synthesis Planning",
        "source": "ChemRAG Demo",
        "text":   """Retrosynthesis introduced by E J Corey works backwards from target molecule
to simpler precursors. Computer aided synthesis planning uses machine learning with template
free seq2seq neural networks treating SMILES as sequences. The USPTO 50K dataset with 50000
reactions across 10 classes is the standard benchmark. State of the art models achieve over
85 percent Top 1 accuracy on USPTO 50K. Reaction classes include heteroatom alkylation
acylation C C bond formation heterocycle formation protections deprotections reductions
oxidations functional group interconversion FGI and functional group addition FGA. Beam
search generates candidate reactants ranked by log probability score. SMILES augmentation
generates multiple valid SMILES per molecule improving generalisation by 8 to 10 percent.
Reaxys Predictive Retrosynthesis integrates AI with over 500 million curated reactions.""",
    },
    {
        "doc_id": "sample_chembert",
        "title":  "ChemBERT and Transformer Models for Chemistry",
        "source": "ChemRAG Demo",
        "text":   """ChemBERT is BERT pre trained on 77 million SMILES strings from PubChem
learning molecular representations encoding structure bonding and functional groups. SMILES
tokens include each atom bond bracket as one token. Fine tuned ChemBERT achieves strong
performance on solubility toxicity bioactivity prediction tasks. The Molecular Transformer
by Schwaller applies seq2seq transformer to reaction prediction treating SMILES as source
and target sequences achieving state of the art performance. Graph Neural Networks represent
molecules as graphs with atoms as nodes and bonds as edges enabling message passing to
aggregate local chemical environment. MPNNs iterate over graph neighbourhood to build
molecular representations. Multi modal architectures combining SMILES transformers with
GNNs and molecular fingerprints achieve best performance capturing complementary aspects.""",
    },
    {
        "doc_id": "sample_ner",
        "title":  "Chemical Named Entity Recognition and Information Extraction",
        "source": "ChemRAG Demo",
        "text":   """Chemical NER identifies compound names formulas SMILES strings protein names
in scientific text. Challenges include diverse nomenclature such as IUPAC name common name
abbreviation CAS number and PubChem CID. ChemBERT MatBERT BioBERT outperform general BERT
on chemistry text. BIO tagging uses Beginning Inside Outside labels for token classification.
Key datasets include BC5CDR CHEMDNER and NLMChem. Evaluation uses entity level precision
recall and F1 score. Elsevier enrichment pipelines for Reaxys and Embase use NER then
relation extraction identifying reactions between entities entity linking normalising to
database identifiers and attribute extraction for yield temperature and solvent. Hugging
Face Transformers provides fine tuning framework for chemical NER models.""",
    },
    {
        "doc_id": "sample_rag",
        "title":  "RAG Retrieval Augmented Generation for Scientific QA",
        "source": "ChemRAG Demo",
        "text":   """RAG combines information retrieval with language model generation for
grounded citation backed answers. Pipeline has four stages: document ingestion chunking
embedding retrieval and generation. Document ingestion chunks text into overlapping passages
embeds using sentence encoder stores in vector database. Retrieval encodes user query finds
top k similar chunks by cosine similarity. Generation passes retrieved chunks as context to
LLM with query. RAG prevents hallucination by anchoring generation to retrieved documents.
Evaluation uses context relevance faithfulness and answer relevance metrics. RAGAS framework
automates evaluation. FAISS IndexFlatIP uses inner product equivalent to cosine similarity
on normalised vectors. OpenSearch combines HNSW vector search with BM25 keyword search for
hybrid retrieval. Hybrid retrieval outperforms pure dense or pure sparse retrieval for
chemistry queries where exact chemical names and semantic meaning both matter.""",
    },
]


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("ChemRAG API starting")
    try:
        client = get_client()
        create_index(client)
        n = count_chunks(client)
        logger.info("OpenSearch ready | chunks={}", n)
    except Exception as e:
        logger.warning("OpenSearch not available at startup: {} — will retry on first request", e)
    yield
    logger.info("ChemRAG API shutdown")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ChemRAG Production API",
    description="Production RAG for chemistry literature — ChemBERT + OpenSearch + Groq",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class IngestRequest(BaseModel):
    title:  str
    text:   str
    source: str = "manual"
    doc_id: str | None = None

class QueryRequest(BaseModel):
    question: str
    top_k:    int = 5


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.post("/ingest")
async def ingest(req: IngestRequest):
    """Ingest a single document."""
    if not req.text.strip():
        raise HTTPException(400, "Text cannot be empty")
    try:
        result = ingest_document(req.title, req.text, req.source, req.doc_id)
        return result
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/ingest/samples")
async def ingest_samples():
    """Ingest all built-in chemistry sample documents."""
    results = []
    for doc in SAMPLES:
        try:
            r = ingest_document(
                title=doc["title"], text=doc["text"],
                source=doc["source"], doc_id=doc["doc_id"]
            )
            results.append(r)
        except Exception as e:
            results.append({"doc_id": doc["doc_id"], "error": str(e)})
    total = count_chunks(get_client())
    return {"ingested": len(results), "total_chunks": total, "details": results}


@app.post("/query")
async def query(req: QueryRequest):
    """RAG query — ChemBERT embedding + hybrid OpenSearch retrieval + Groq generation."""
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty")
    try:
        return query_rag(req.question, top_k=req.top_k)
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/documents")
async def documents():
    """List all ingested documents."""
    client = get_client()
    return get_documents(client)


@app.get("/health")
async def health():
    """Health check."""
    try:
        client = get_client()
        n      = count_chunks(client)
        docs   = get_documents(client)
        return {
            "status":        "ok",
            "embedding":     "ChemBERT (seyonec/ChemBERTa-zinc-base-v1, 768-dim)",
            "vector_index":  "HNSW (OpenSearch knn_vector)",
            "text_index":    "BM25 (OpenSearch multi_match)",
            "retrieval":     "Hybrid (HNSW + BM25)",
            "llm":           "llama-3.1-8b-instant (Groq)",
            "chunk_count":   n,
            "document_count":len(docs),
        }
    except Exception as e:
        return {"status": "error", "detail": str(e)}
