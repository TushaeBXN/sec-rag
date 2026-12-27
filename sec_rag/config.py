"""Configuration for sec-rag."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Settings:
    persist_dir: Path = Path(os.getenv("SEC_RAG_PERSIST_DIR", "./chroma_db"))
    collection_name: str = os.getenv("SEC_RAG_COLLECTION", "security_docs")
    chunk_size: int = int(os.getenv("SEC_RAG_CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("SEC_RAG_CHUNK_OVERLAP", "150"))
    embedder: str = os.getenv("SEC_RAG_EMBEDDER", "auto")  # auto | ollama | local
    ollama_url: str = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    ollama_embed_model: str = os.getenv("SEC_RAG_EMBED_MODEL", "nomic-embed-text")
    ollama_chat_model: str = os.getenv("SEC_RAG_CHAT_MODEL", "llama3.2")
    rrf_k: int = int(os.getenv("SEC_RAG_RRF_K", "60"))
