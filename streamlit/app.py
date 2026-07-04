"""
app.py — ChemRAG Production Streamlit Frontend
Connects to FastAPI backend running locally or on HuggingFace Spaces
"""
import os
import requests
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(
    page_title="ChemRAG Production",
    page_icon="🧪", layout="wide",
    initial_sidebar_state="expanded",
)

# Read API base from Streamlit secrets or environment
try:
    API_BASE = st.secrets["API_BASE"]
except Exception:
    API_BASE = os.environ.get("API_BASE", "http://localhost:8000")

st.markdown("""
<style>
.answer-box {
    background: #f0fff4; border: 2px solid #2d6a4f;
    border-radius: 10px; padding: 20px; margin: 12px 0;
    font-size: 0.95rem; line-height: 1.8; color: #1a202c;
}
.metric-pill {
    display: inline-block; padding: 4px 12px;
    border-radius: 20px; font-size: 0.78rem;
    font-weight: 600; margin: 2px;
}
.pill-blue  { background: rgba(91,141,217,0.15); color:#1F4E79; border:1px solid #1F4E79; }
.pill-green { background: rgba(45,106,79,0.15);  color:#2d6a4f; border:1px solid #2d6a4f; }
.pill-gold  { background: rgba(184,134,11,0.15); color:#B8860B; border:1px solid #B8860B; }
section[data-testid="stSidebar"] { background: #0a1628; }
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
</style>
""", unsafe_allow_html=True)


# ── API helpers ───────────────────────────────────────────────────────────────
def api_get(path):
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}

def api_post(path, data):
    try:
        r = requests.post(f"{API_BASE}{path}", json=data, timeout=120)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:16px 0 8px'>
        <div style='font-size:2.4rem'>🧪</div>
        <div style='font-size:1.1rem;font-weight:700'>ChemRAG Production</div>
        <div style='font-size:0.7rem;opacity:0.5'>Dr. Mushtaq Ali · KIT</div>
    </div>""", unsafe_allow_html=True)
    st.divider()

    page = st.radio("Navigation", [
        "🏠 Home", "💬 Ask ChemRAG",
        "📥 Ingest", "📚 Library", "🔬 Architecture",
    ], label_visibility="collapsed")

    st.divider()

    # Health check
    health = api_get("/health")
    if "error" not in health:
        st.markdown(f"**Docs:** {health.get('document_count', 0)}  |  **Chunks:** {health.get('chunk_count', 0)}")
        st.markdown("🟢 **API online**")
        st.markdown(f"🔵 **{health.get('embedding', 'ChemBERT')[:20]}**")
        st.markdown(f"🟣 **{health.get('retrieval', 'Hybrid')[:20]}**")
    else:
        st.error("API offline — start the backend")

    st.divider()
    top_k = st.slider("Retrieve k chunks", 1, 10, 5)


EXAMPLES = [
    "What is the relationship between LogP and drug solubility?",
    "How does retrosynthesis work and what is USPTO 50K?",
    "Explain how ChemBERT represents molecular structures",
    "How does RAG prevent hallucination in LLMs?",
    "What reaction classes are in the USPTO 50K dataset?",
    "Explain Lipinski rule of five for drug discovery",
    "How does hybrid retrieval combine HNSW and BM25?",
    "What is the difference between dense and sparse retrieval?",
    "How does SMILES augmentation improve retrosynthesis models?",
    "What is chemical named entity recognition?",
]

# ── HOME ──────────────────────────────────────────────────────────────────────
if page == "🏠 Home":
    st.title("🧪 ChemRAG — Production RAG System")
    st.caption("ChemBERT embeddings · OpenSearch HNSW + BM25 hybrid · Groq LLM · Dr. Mushtaq Ali · KIT")

    st.markdown("""
    <div style='margin:12px 0'>
        <span class="metric-pill pill-blue">① ChemBERT Embed (768-dim)</span> →
        <span class="metric-pill pill-green">② OpenSearch HNSW</span> +
        <span class="metric-pill pill-gold">BM25 Hybrid</span> →
        <span class="metric-pill pill-blue">③ Context Assembly</span> →
        <span class="metric-pill pill-green">④ Groq LLM</span>
    </div>""", unsafe_allow_html=True)

    health = api_get("/health")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents",    health.get("document_count", 0))
    c2.metric("Chunks",       health.get("chunk_count", 0))
    c3.metric("Embedding",    "ChemBERT 768-dim")
    c4.metric("Vector Index", "HNSW + BM25")

    st.divider()
    cl, cr = st.columns(2)
    with cl:
        st.subheader("Quick Start")
        st.markdown("""
        1. Go to **📥 Ingest** → **Load Sample Docs**
        2. Go to **💬 Ask ChemRAG** → ask a question
        3. See grounded answer with hybrid retrieval scores
        """)
    with cr:
        st.subheader("Try these questions")
        for ex in EXAMPLES[:5]:
            if st.button(ex, key=f"h_{ex[:15]}"):
                st.session_state["pq"] = ex
                st.rerun()

# ── ASK ───────────────────────────────────────────────────────────────────────
elif page == "💬 Ask ChemRAG":
    st.header("💬 Ask ChemRAG")

    default_q = st.session_state.pop("pq", st.session_state.get("lq", ""))
    question  = st.text_input(
        "Your chemistry question", value=default_q,
        placeholder="e.g. What is the relationship between LogP and solubility?",
    )

    ca, cb = st.columns([3, 1])
    with ca:
        ask = st.button("🔍 Ask ChemRAG", type="primary", use_container_width=True)
    with cb:
        if st.button("Clear", use_container_width=True):
            st.session_state.pop("result", None)
            st.rerun()

    st.caption("Quick examples:")
    cols = st.columns(3)
    for i, ex in enumerate(EXAMPLES[:6]):
        with cols[i % 3]:
            if st.button(ex[:44], key=f"ex_{i}", use_container_width=True):
                st.session_state["pq"] = ex
                st.rerun()

    if ask and question.strip():
        st.session_state["lq"] = question.strip()
        with st.spinner("ChemBERT embedding → OpenSearch hybrid search → Groq generation..."):
            result = api_post("/query", {"question": question.strip(), "top_k": top_k})
            if "error" not in result:
                st.session_state["result"] = result
            else:
                st.error(f"Query failed: {result['error']}")

    result = st.session_state.get("result")
    if not result:
        st.stop()

    st.divider()

    # Retrieval info
    st.markdown(f"""
    <div style='margin-bottom:12px'>
        <span class="metric-pill {'pill-green' if result.get('grounded') else 'pill-gold'}">
            {'✅ Grounded answer' if result.get('grounded') else '⚠️ No results'}
        </span>
        <span class="metric-pill pill-blue">
            {result.get('retrieval_count', 0)} chunks · {result.get('retrieval_type', 'hybrid')}
        </span>
    </div>""", unsafe_allow_html=True)

    if not result.get("grounded"):
        st.warning(result.get("answer", "No answer"))
        st.stop()

    # Answer
    answer_html = result["answer"].replace("\n", "<br>")
    st.markdown(f'<div class="answer-box">{answer_html}</div>', unsafe_allow_html=True)

    # Sources
    sources = result.get("sources", [])
    if sources:
        st.subheader(f"📚 Sources ({len(sources)})")

        if len(sources) > 1:
            fig = go.Figure(go.Bar(
                x=[s["score"] for s in sources],
                y=[s["title"][:35] for s in sources],
                orientation="h",
                marker_color=["#2d6a4f" if i == 0 else "#68d391"
                              for i in range(len(sources))],
                text=[f"{s['score']:.3f}" for s in sources],
                textposition="outside",
            ))
            fig.update_layout(
                title="Hybrid Retrieval Scores (HNSW dense + BM25 sparse)",
                height=max(150, len(sources) * 45),
                margin=dict(l=0, r=60, t=40, b=20),
                xaxis_title="Hybrid Score",
            )
            st.plotly_chart(fig, use_container_width=True)

        for s in sources:
            with st.expander(f"📄 {s['title']}  (score: {s['score']:.4f})"):
                st.write(f"**Source:** {s['source']}")
                st.write(s["excerpt"])

# ── INGEST ────────────────────────────────────────────────────────────────────
elif page == "📥 Ingest":
    st.header("📥 Ingest Documents")
    tab1, tab2, tab3 = st.tabs(["📦 Sample Docs", "📝 Paste Text", "📄 Upload PDF"])

    with tab1:
        st.markdown("""
        Ingest 5 built-in chemistry documents:
        - Aqueous Solubility in Drug Discovery
        - Retrosynthesis and CASP
        - ChemBERT and Transformer Models
        - Chemical NER and Information Extraction
        - RAG for Scientific QA
        """)
        if st.button("⚡ Load Sample Documents", type="primary"):
            with st.spinner("Embedding with ChemBERT → indexing in OpenSearch..."):
                r = api_post("/ingest/samples", {})
                if "error" not in r:
                    st.success(f"Ingested {r.get('ingested', 0)} documents — {r.get('total_chunks', 0)} chunks in OpenSearch")
                else:
                    st.error(f"Failed: {r['error']}")
            st.rerun()

    with tab2:
        title  = st.text_input("Title", placeholder="Review of Solubility Models")
        source = st.text_input("Source URL", value="manual")
        text   = st.text_area("Paste text here", height=200)
        if st.button("📝 Ingest Text", type="primary"):
            if not title or not text:
                st.error("Title and text required")
            else:
                with st.spinner("Embedding with ChemBERT → indexing..."):
                    r = api_post("/ingest", {"title": title, "text": text, "source": source})
                    if "error" not in r:
                        st.success(f"Ingested {r.get('chunks', 0)} chunks into OpenSearch")
                    else:
                        st.error(f"Failed: {r['error']}")
                st.rerun()

    with tab3:
        try:
            import fitz
            uploaded = st.file_uploader("Upload PDF", type=["pdf"])
            if uploaded:
                pdf_title  = st.text_input("Paper title",
                                           value=uploaded.name.replace(".pdf", ""))
                pdf_source = st.text_input("DOI or URL",
                                           placeholder="https://doi.org/...")
                if st.button("Extract and Ingest PDF", type="primary"):
                    with st.spinner("Extracting text → ChemBERT embedding → OpenSearch indexing..."):
                        pdf_bytes = uploaded.read()
                        doc       = fitz.open(stream=pdf_bytes, filetype="pdf")
                        pages     = [doc[i].get_text() for i in range(len(doc))]
                        doc.close()
                        full_text = " ".join(" ".join(pages).split())
                        n_words   = len(full_text.split())
                        if n_words < 50:
                            st.error("Very little text — PDF may be image-based")
                        else:
                            st.info(f"Extracted {n_words:,} words from {len(pages)} pages")
                            r = api_post("/ingest", {
                                "title": pdf_title, "text": full_text,
                                "source": pdf_source or uploaded.name,
                            })
                            if "error" not in r:
                                st.success(f"Ingested {r.get('chunks', 0)} chunks into OpenSearch")
                            else:
                                st.error(f"Failed: {r['error']}")
                    st.rerun()
        except ImportError:
            st.warning("Run: pip install pymupdf")

# ── LIBRARY ───────────────────────────────────────────────────────────────────
elif page == "📚 Library":
    st.header("📚 Document Library")
    docs = api_get("/documents")
    if isinstance(docs, list) and docs:
        st.metric("Total documents in OpenSearch", len(docs))
        for doc in docs:
            with st.expander(f"📄 {doc['title']}  ({doc['chunk_count']} chunks)"):
                st.write(f"**Source:** {doc['source']}")
                st.write(f"**Doc ID:** `{doc['doc_id']}`")
    else:
        st.info("No documents yet — go to Ingest")

# ── ARCHITECTURE ──────────────────────────────────────────────────────────────
elif page == "🔬 Architecture":
    st.header("🔬 Production RAG Architecture")

    for title, body in [
        ("① Document Ingestion",
         "Text chunked into 150-word overlapping windows with 20-word overlap. "
         "Each chunk embedded with ChemBERT (seyonec/ChemBERTa-zinc-base-v1) — "
         "768-dimensional vectors via HuggingFace Inference API. "
         "Vectors indexed in OpenSearch knn_vector field with HNSW algorithm."),
        ("② OpenSearch — HNSW Vector Index",
         "HNSW (Hierarchical Navigable Small World) builds a multi-layer graph "
         "where similar vectors are connected. Search navigates from coarse to fine layers. "
         "O(log n) search time vs O(n) for flat search. "
         "Parameters: m=16 connections per node, ef_construction=128, ef_search=100. "
         "Same indexing used by Qdrant, Pinecone, Weaviate in production."),
        ("③ BM25 Text Index",
         "OpenSearch automatically builds a BM25 inverted index on the text field. "
         "BM25 scores documents by term frequency and inverse document frequency. "
         "Essential for exact chemical name matching — ibuprofen must match ibuprofen "
         "regardless of semantic embedding similarity."),
        ("④ Hybrid Retrieval",
         "HNSW dense search returns top-20 semantically similar chunks. "
         "BM25 sparse search returns top-20 keyword matching chunks. "
         "Scores normalised to 0-1 range. Combined: 0.6 x dense + 0.4 x sparse. "
         "Deduplicated by doc_id. Returns top-5 highest hybrid score chunks. "
         "Why 0.6/0.4: chemistry queries need semantic understanding (dense) "
         "slightly more than exact matching (sparse)."),
        ("⑤ ChemBERT vs all-MiniLM",
         "all-MiniLM-L6-v2: 22M params, 384-dim, general English, fast on CPU. "
         "ChemBERT: 110M params, 768-dim, trained on 77M PubChem SMILES, chemistry-specific. "
         "ChemBERT understands: LogP = lipophilicity = partition coefficient. "
         "all-MiniLM may miss these domain-specific semantic relationships. "
         "For Reaxys/Embase production: ChemBERT for chemistry, BioBERT for biomedical."),
        ("⑥ Groq LLM Generation",
         "llama-3.1-8b-instant via Groq API — free, 200+ tokens/sec. "
         "System prompt constrains LLM to answer ONLY from retrieved context. "
         "Temperature 0.1 for factual chemistry answers. "
         "Grounding: every claim traceable to retrieved document. "
         "Swap to GPT-4 or Claude by changing one line."),
        ("⑦ Evaluation — RAGAS",
         "Faithfulness: are all answer claims supported by retrieved context? "
         "Answer Relevance: does answer address the question? "
         "Context Precision: are retrieved chunks relevant to the question? "
         "For Elsevier production: entity-level precision/recall against "
         "gold-standard expert-annotated corpus."),
    ]:
        with st.expander(title):
            st.write(body)

    st.subheader("Production Stack")
    c1, c2, c3, c4 = st.columns(4)
    for col, name, detail in [
        (c1, "ChemBERT", "768-dim\nHuggingFace API"),
        (c2, "OpenSearch", "HNSW + BM25\nHybrid retrieval"),
        (c3, "FastAPI",   "REST API\nAsync Python"),
        (c4, "Groq",      "llama-3.1-8b\nFree LLM"),
    ]:
        col.metric(name, detail.split("\n")[0], detail.split("\n")[1])
