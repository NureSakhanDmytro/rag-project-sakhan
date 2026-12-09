"""Embedding model: all-MiniLM-L6-v2 served by Ollama (model tag `all-minilm`, 384 dimensions).

Ollama's `all-minilm` is the sentence-transformers model all-MiniLM-L6-v2 converted to GGUF; it is used
through Ollama because PyTorch (needed by the sentence-transformers library) is a large dependency for a
laptop with little free disk space. Vectors are L2-normalised, so cosine similarity = dot product.
"""
import numpy as np
import ollama

from src.config import SETTINGS

CFG = SETTINGS["embedding"]


def chunk_text_for_embedding(chunk: dict) -> str:
    """The title is prepended so that every chunk carries the topic of its paper."""
    return f"{chunk['title']}. {chunk['text']}"


def embed(texts: list) -> np.ndarray:
    out = []
    for i in range(0, len(texts), CFG["batch_size"]):
        resp = ollama.embed(model=CFG["model"], input=texts[i:i + CFG["batch_size"]])
        out.extend(resp["embeddings"])
    v = np.asarray(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-12)


def embed_query(q: str) -> np.ndarray:
    return embed([q])[0]
