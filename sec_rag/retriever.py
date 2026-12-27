"""Hybrid retriever: ChromaDB dense search + BM25 sparse search + RRF + Reranking."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import chromadb

from sec_rag.config import Settings
from sec_rag.embeddings import Embedder, create_embedder, tokenize
from sec_rag.ingest import Chunk

SearchMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


@dataclass
class SearchResult:
    chunk_id: str
    text: str
    source: str
    page: int
    section: str
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    final_score: float = 0.0


class BM25Index:
    """Lightweight Okapi BM25 index over chunk texts."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self.doc_tokens: list[list[str]] = []
        self.doc_freqs: Counter[str] = Counter()
        self.avg_dl: float = 0.0

    def build(self, items: list[tuple[str, str]]) -> None:
        self.doc_ids = []
        self.doc_tokens = []
        self.doc_freqs = Counter()

        for doc_id, text in items:
            tokens = tokenize(text)
            self.doc_ids.append(doc_id)
            self.doc_tokens.append(tokens)
            for tok in set(tokens):
                self.doc_freqs[tok] += 1

        total_len = sum(len(t) for t in self.doc_tokens)
        self.avg_dl = total_len / len(self.doc_tokens) if self.doc_tokens else 0.0

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        if not self.doc_ids:
            return []
        q_tokens = tokenize(query)
        n_docs = len(self.doc_ids)
        scores: list[tuple[str, float]] = []

        for idx, tokens in enumerate(self.doc_tokens):
            if not tokens:
                continue
            tf = Counter(tokens)
            dl = len(tokens)
            score = 0.0
            for tok in q_tokens:
                df = self.doc_freqs.get(tok, 0)
                if df == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                freq = tf[tok]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_dl, 1e-9)))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0:
                scores.append((self.doc_ids[idx], score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class HybridRetriever:
    """Manages ChromaDB persistence, BM25 indexing, RRF fusion, and reranking."""

    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None) -> None:
        self.settings = settings or Settings()
        self.embedder = embedder or create_embedder(
            mode=self.settings.embedder,
            ollama_url=self.settings.ollama_url,
            ollama_model=self.settings.ollama_embed_model,
        )
        Path(self.settings.persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.settings.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.bm25 = BM25Index()
        self._chunk_cache: dict[str, dict] = {}
        self._refresh_bm25()

    def _refresh_bm25(self) -> None:
        data = self.collection.get(include=["documents", "metadatas"])
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []

        self._chunk_cache = {}
        items: list[tuple[str, str]] = []
        for cid, doc, meta in zip(ids, docs, metas):
            self._chunk_cache[cid] = {"text": doc, "meta": meta or {}}
            items.append((cid, doc))
        self.bm25.build(items)

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        self.client.delete_collection(self.settings.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._refresh_bm25()

    def index_chunks(self, chunks: list[Chunk], batch_size: int = 64) -> int:
        if not chunks:
            return 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c.text for c in batch]
            embeddings = self.embedder.embed_documents(texts)
            self.collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=texts,
                metadatas=[c.to_metadata() for c in batch],
                embeddings=embeddings,
            )
        self._refresh_bm25()
        return len(chunks)

    def _rerank_score(self, query: str, result: SearchResult) -> float:
        """Lexical-coverage + exact-phrase + section-match reranker on top of RRF."""
        q_tokens = set(tokenize(query))
        if not q_tokens:
            return result.rrf_score
        doc_tokens = set(tokenize(result.text))
        section_tokens = set(tokenize(result.section))

        coverage = len(q_tokens & doc_tokens) / len(q_tokens)
        section_hit = len(q_tokens & section_tokens) / len(q_tokens)
        exact_phrase = 1.0 if query.lower().strip() in result.text.lower() else 0.0

        return result.rrf_score + 0.015 * coverage + 0.010 * section_hit + 0.020 * exact_phrase

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: SearchMode = "hybrid_rerank",
        candidate_k: int = 20,
    ) -> list[SearchResult]:
        if self.count() == 0:
            return []

        k_fetch = min(max(candidate_k, top_k), self.count())
        dense_ranks: dict[str, int] = {}
        dense_scores: dict[str, float] = {}
        bm25_ranks: dict[str, int] = {}
        bm25_scores: dict[str, float] = {}

        if mode in {"dense", "hybrid", "hybrid_rerank"}:
            q_emb = self.embedder.embed_query(query)
            res = self.collection.query(query_embeddings=[q_emb], n_results=k_fetch, include=["distances"])
            ids = (res.get("ids") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]
            for rank, (cid, dist) in enumerate(zip(ids, dists), start=1):
                dense_ranks[cid] = rank
                dense_scores[cid] = max(0.0, 1.0 - float(dist))

        if mode in {"bm25", "hybrid", "hybrid_rerank"}:
            for rank, (cid, score) in enumerate(self.bm25.search(query, top_k=k_fetch), start=1):
                bm25_ranks[cid] = rank
                bm25_scores[cid] = score

        candidate_ids = set(dense_ranks) | set(bm25_ranks)
        results: list[SearchResult] = []
        rrf_k = self.settings.rrf_k

        for cid in candidate_ids:
            cached = self._chunk_cache.get(cid)
            if not cached:
                continue
            meta = cached["meta"]
            rrf = 0.0
            if cid in dense_ranks:
                rrf += 1.0 / (rrf_k + dense_ranks[cid])
            if cid in bm25_ranks:
                rrf += 1.0 / (rrf_k + bm25_ranks[cid])

            item = SearchResult(
                chunk_id=cid,
                text=cached["text"],
                source=str(meta.get("source", "")),
                page=int(meta.get("page", 1)),
                section=str(meta.get("section", "")),
                dense_score=dense_scores.get(cid, 0.0),
                bm25_score=bm25_scores.get(cid, 0.0),
                rrf_score=rrf,
            )

            if mode == "dense":
                item.final_score = item.dense_score
            elif mode == "bm25":
                item.final_score = item.bm25_score
            elif mode == "hybrid":
                item.final_score = item.rrf_score
            else:
                item.final_score = self._rerank_score(query, item)

            results.append(item)

        results.sort(key=lambda r: r.final_score, reverse=True)
        return results[:top_k]
