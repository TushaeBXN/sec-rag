"""Pluggable embedding backends: Ollama (local) and deterministic offline hashing."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx


TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-./:]*")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class LocalHashEmbedder:
    """Zero-dependency deterministic feature-hashing embedder (L2-normalized).

    Captures unigrams and bigrams so dense retrieval works completely offline
    in CI, tests, and air-gapped environments without downloading model weights.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"local-hash-{dim}"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize(text)
        if not tokens:
            return vec

        features = list(tokens)
        features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class OllamaEmbedder:
    """Calls a local Ollama server's /api/embeddings endpoint."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434", model: str = "nomic-embed-text") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = f"ollama:{model}"

    def _embed_one(self, text: str) -> list[float]:
        resp = httpx.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
            timeout=30.0,
        )
        resp.raise_for_status()
        return resp.json()["embedding"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


def create_embedder(mode: str, ollama_url: str, ollama_model: str) -> Embedder:
    if mode == "local":
        return LocalHashEmbedder()

    if mode in {"ollama", "auto"}:
        try:
            resp = httpx.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=1.5)
            if resp.status_code == 200:
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                if any(m.startswith(ollama_model) for m in models):
                    return OllamaEmbedder(base_url=ollama_url, model=ollama_model)
        except Exception:
            if mode == "ollama":
                raise
    return LocalHashEmbedder()
