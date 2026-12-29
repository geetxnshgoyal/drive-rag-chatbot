"""Text -> vectors, in batches, with a local model."""

import httpx
import numpy as np

import config as C


def embed(texts, kind):
    """One unit-length vector per text, so a dot product is the cosine similarity. kind: "document" or "query"."""
    out = []
    for i in range(0, len(texts), 16):  # small batches stay inside the model's limits
        r = httpx.post(f"{C.OLLAMA_URL}/api/embed", timeout=120,
                       json={"model": C.EMBED_MODEL, "input": [f"search_{kind}: {t}" for t in texts[i:i + 16]]})
        r.raise_for_status()
        out += r.json()["embeddings"]
    m = np.array(out, dtype="float32")
    return m / np.linalg.norm(m, axis=1, keepdims=True)
