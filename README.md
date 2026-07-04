# ChemRAG Production
## RAG System for Chemistry Literature
### ChemBERT (768-dim) + OpenSearch (HNSW + BM25) + Groq LLM

**Built by Dr. Mushtaq Ali, KIT**

---

## Architecture

```
Chemistry Paper / PDF
        ↓
① Chunking (150 words, 20-word overlap)
        ↓
② ChemBERT Embedding (768-dim, HuggingFace API)
        ↓
③ OpenSearch Index
   ├── HNSW vector field (knn_vector, cosinesimil)
   └── BM25 text field (multi_match)
        ↓
④ Hybrid Retrieval (0.6 × HNSW + 0.4 × BM25)
        ↓
⑤ Groq LLM (llama-3.1-8b-instant)
        ↓
Grounded answer + cited sources
```

---

## Step-by-Step Setup

### STEP 1 — Prerequisites

Install Docker Desktop:
```
https://www.docker.com/products/docker-desktop/
```

Install Python packages:
```bash
pip install -r api/requirements.txt
pip install -r streamlit/requirements.txt
```

---

### STEP 2 — Get API Keys (all free)

**HuggingFace token (for ChemBERT embedding):**
1. Go to https://huggingface.co/settings/tokens
2. Click "New token" → Read permission
3. Copy token starting with hf_

**Groq API key (for LLM generation):**
1. Go to https://console.groq.com/keys
2. Create new key
3. Copy key starting with gsk_

---

### STEP 3 — Configure environment

Edit .env file:
```
HF_TOKEN=hf_your_token_here
GROQ_API_KEY=gsk_your_key_here
```

---

### STEP 4 — Start OpenSearch with Docker

```bash
docker-compose up -d
```

Wait 30 seconds for OpenSearch to start. Verify:
```bash
curl http://localhost:9200
```
Should return JSON with cluster info.

Optional — OpenSearch Dashboards UI at: http://localhost:5601

---

### STEP 5 — Start FastAPI backend

```bash
cd api
uvicorn main:app --reload --port 8000
```

Test:
```bash
curl http://localhost:8000/health
```

---

### STEP 6 — Start Streamlit frontend

Open new terminal:
```bash
cd streamlit
streamlit run app.py
```

App opens at: http://localhost:8501

---

### STEP 7 — Ingest documents

In the Streamlit app:
1. Click "📥 Ingest" → "Load Sample Documents"
2. Wait for ChemBERT embedding + OpenSearch indexing
3. Sidebar shows "Docs: 5 | Chunks: X"

---

### STEP 8 — Ask questions

1. Click "💬 Ask ChemRAG"
2. Type: "What is the relationship between LogP and drug solubility?"
3. Click "Ask ChemRAG"
4. See grounded answer with hybrid retrieval scores

---

## Windows Commands (PowerShell)

```powershell
# Start OpenSearch
docker-compose up -d

# Start API
cd api
$env:HF_TOKEN="hf_your_token"
$env:GROQ_API_KEY="gsk_your_key"
uvicorn main:app --reload --port 8000

# Start Streamlit (new terminal)
cd streamlit
$env:API_BASE="http://localhost:8000"
streamlit run app.py
```

---

## Key Technical Points

**Why OpenSearch over FAISS:**
- FAISS is in-memory — resets on restart
- OpenSearch is persistent — data survives restarts
- OpenSearch has HNSW + BM25 in one system (hybrid retrieval)
- Elsevier already uses OpenSearch in production

**Why ChemBERT over all-MiniLM:**
- all-MiniLM: 22M params, 384-dim, general English
- ChemBERT: 110M params, 768-dim, trained on 77M PubChem SMILES
- ChemBERT understands: LogP = lipophilicity = partition coefficient
- Better retrieval for chemistry-specific queries

**Why hybrid retrieval:**
- Dense HNSW: finds semantically similar chunks
- Sparse BM25: finds exact chemical name matches
- Combined: ibuprofen matches exactly AND synthesis context retrieved

**HNSW parameters:**
- m=16: connections per node
- ef_construction=128: index build quality
- ef_search=100: search accuracy
- cosinesimil: cosine similarity distance metric

---

## File Structure

```
chemrag-production/
├── docker-compose.yml      ← OpenSearch + Dashboards
├── .env                    ← API keys
├── README.md               ← This file
├── api/
│   ├── main.py             ← FastAPI endpoints
│   ├── rag.py              ← RAG pipeline
│   ├── vectorstore.py      ← OpenSearch HNSW + BM25
│   ├── embedder.py         ← ChemBERT via HuggingFace
│   └── requirements.txt
└── streamlit/
    ├── app.py              ← Streamlit UI
    └── requirements.txt
```
