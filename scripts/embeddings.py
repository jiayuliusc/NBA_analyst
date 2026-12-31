"""Shared vector model and version metadata for reproducible evaluation."""

from __future__ import annotations

import math

import ollama

MODEL = "nomic-embed-text:latest"
DIMENSIONS = 768


def model_digest() -> str:
    for model in ollama.list().models:
        if model.model == MODEL and model.digest:
            return model.digest
    raise RuntimeError(f"Install the {MODEL} model in Ollama.")


def embed_texts(texts: list[str]) -> list[list[float]]:
    vectors = ollama.embed(model=MODEL, input=texts, truncate=False).embeddings
    if len(vectors) != len(texts) or any(
        len(vector) != DIMENSIONS
        or not all(math.isfinite(value) for value in vector)
        or not any(vector)
        for vector in vectors
    ):
        raise RuntimeError(f"Ollama returned invalid {DIMENSIONS}-dimension embeddings.")
    return vectors
