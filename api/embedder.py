"""
embedder.py — ChemBERT embedding via HuggingFace Inference API

Model: seyonec/ChemBERTa-zinc-base-v1
  - Pre-trained on 77M SMILES strings from PubChem
  - 768-dimensional output
  - Better chemistry vocabulary than all-MiniLM-L6-v2
  - Free via HuggingFace Inference API

Why ChemBERT over all-MiniLM:
  - Understands SMILES notation
  - Knows chemical terminology: LogP, TPSA, IC50, SMARTS
  - Semantic similarity between chemistry concepts is more accurate
  - 768-dim vs 384-dim — richer representation
"""
import os
import time
import numpy as np
import requests
from loguru import logger

HF_TOKEN   = os.environ.get("HF_TOKEN", "")
MODEL_URL  = "https://api-inference.huggingface.co/models/seyonec/ChemBERTa-zinc-base-v1"
DIM        = 768


def embed(texts: list[str], retries: int = 3) -> list[list[float]]:
    """
    Embed a list of texts using ChemBERTa via HuggingFace Inference API.

    Returns list of 768-dim L2-normalised float vectors.

    ChemBERTa returns per-token embeddings (shape: [n_tokens, 768]).
    We mean-pool across tokens to get a single sentence vector,
    then L2-normalise so cosine similarity = dot product.
    """
    if not HF_TOKEN:
        raise ValueError("HF_TOKEN not set — get one at huggingface.co/settings/tokens")

    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    payload = {
        "inputs":  texts,
        "options": {"wait_for_model": True},
    }

    for attempt in range(retries):
        try:
            r = requests.post(MODEL_URL, headers=headers, json=payload, timeout=60)

            # Model loading — wait and retry
            if r.status_code == 503:
                wait = 20 * (attempt + 1)
                logger.info("Model loading, waiting {}s...", wait)
                time.sleep(wait)
                continue

            r.raise_for_status()
            result = r.json()

            embeddings = []
            for item in result:
                arr = np.array(item)
                if arr.ndim == 2:
                    # Per-token embeddings — mean pool
                    vec = arr.mean(axis=0)
                else:
                    vec = arr
                # L2 normalise
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                embeddings.append(vec.tolist())

            logger.debug("Embedded {} texts with ChemBERT", len(texts))
            return embeddings

        except requests.exceptions.Timeout:
            logger.warning("Timeout on attempt {}/{}", attempt + 1, retries)
            if attempt == retries - 1:
                raise
            time.sleep(5)
        except Exception as e:
            logger.error("Embedding failed: {}", e)
            raise

    raise RuntimeError("Embedding failed after all retries")


def embed_query(query: str) -> list[float]:
    """Embed a single query string."""
    return embed([query])[0]
