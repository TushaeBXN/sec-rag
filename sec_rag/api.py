"""FastAPI backend for sec-rag."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sec_rag.config import Settings
from sec_rag.ingest import load_directory
from sec_rag.retriever import HybridRetriever, SearchMode

settings = Settings()
retriever = HybridRetriever(settings=settings)

app = FastAPI(
    title="sec-rag",
    version="0.1.0",
    description="Local-first hybrid RAG API (ChromaDB + BM25 + RRF + Reranking) for security documentation.",
)


class IngestRequest(BaseModel):
    directory: str = Field(..., description="Path to directory containing .pdf, .md, or .txt files")
    reset: bool = Field(False, description="Clear existing index before ingesting")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=25)
    mode: SearchMode = "hybrid_rerank"


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(4, ge=1, le=10)
    mode: SearchMode = "hybrid_rerank"
    use_ollama: bool = True


class Citation(BaseModel):
    chunk_id: str
    source: str
    page: int
    section: str
    score: float
    excerpt: str


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "embedder": retriever.embedder.name,
        "indexed_chunks": retriever.count(),
        "collection": settings.collection_name,
    }


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    target = Path(req.directory).expanduser().resolve()
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=400, detail=f"Directory not found: {target}")

    t0 = time.perf_counter()
    if req.reset:
        retriever.reset()

    chunks = load_directory(
        target,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    count = retriever.index_chunks(chunks)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "ingested_chunks": count,
        "total_chunks": retriever.count(),
        "elapsed_ms": elapsed_ms,
        "embedder": retriever.embedder.name,
    }


@app.post("/search")
def search(req: SearchRequest) -> dict:
    t0 = time.perf_counter()
    hits = retriever.search(req.query, top_k=req.top_k, mode=req.mode)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "query": req.query,
        "mode": req.mode,
        "elapsed_ms": elapsed_ms,
        "results": [
            {
                "chunk_id": h.chunk_id,
                "source": h.source,
                "page": h.page,
                "section": h.section,
                "dense_score": round(h.dense_score, 4),
                "bm25_score": round(h.bm25_score, 4),
                "rrf_score": round(h.rrf_score, 5),
                "final_score": round(h.final_score, 5),
                "text": h.text,
            }
            for h in hits
        ],
    }


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    t0 = time.perf_counter()
    hits = retriever.search(req.query, top_k=req.top_k, mode=req.mode)
    if not hits:
        return {"answer": "No indexed documents matched your query.", "citations": [], "grounded": False}

    citations = [
        Citation(
            chunk_id=h.chunk_id,
            source=h.source,
            page=h.page,
            section=h.section,
            score=round(h.final_score, 5),
            excerpt=h.text[:280],
        )
        for h in hits
    ]

    context = "\n\n".join(
        f"[{i}] ({h.source}, p.{h.page})\n{h.text}" for i, h in enumerate(hits, start=1)
    )
    prompt = (
        "Answer the security question using ONLY the numbered sources below. "
        "Cite sources inline like [1], [2]. If the sources do not cover the answer, say so.\n\n"
        f"Sources:\n{context}\n\nQuestion: {req.query}\nAnswer:"
    )

    answer = ""
    generator = "extractive"
    if req.use_ollama:
        try:
            resp = httpx.post(
                f"{settings.ollama_url.rstrip('/')}/api/generate",
                json={"model": settings.ollama_chat_model, "prompt": prompt, "stream": False},
                timeout=30.0,
            )
            if resp.status_code == 200:
                answer = resp.json().get("response", "").strip()
                generator = f"ollama:{settings.ollama_chat_model}"
        except Exception:
            pass

    if not answer:
        answer = f"Top grounded match from {hits[0].source} (p.{hits[0].page}):\n\n{hits[0].text}"

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "query": req.query,
        "answer": answer,
        "generator": generator,
        "elapsed_ms": elapsed_ms,
        "citations": [c.model_dump() for c in citations],
    }
