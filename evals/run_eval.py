"""Retrieval evaluation benchmark comparing dense, BM25, hybrid (RRF), and hybrid + rerank."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from sec_rag.config import Settings
from sec_rag.ingest import load_directory
from sec_rag.retriever import HybridRetriever, SearchMode


def evaluate_mode(retriever: HybridRetriever, questions: list[dict], mode: SearchMode) -> dict:
    recall_at_1 = 0
    recall_at_3 = 0
    mrr_sum = 0.0
    term_hit_sum = 0.0
    latencies_ms: list[float] = []

    for q in questions:
        t0 = time.perf_counter()
        hits = retriever.search(q["query"], top_k=3, mode=mode)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        expected_source = q["expected_source"]
        expected_terms = [t.lower() for t in q.get("expected_terms", [])]

        rank = None
        for idx, h in enumerate(hits, start=1):
            if h.source == expected_source:
                rank = idx
                break

        if rank == 1:
            recall_at_1 += 1
        if rank is not None and rank <= 3:
            recall_at_3 += 1
            mrr_sum += 1.0 / rank

        if hits and expected_terms:
            top_text = hits[0].text.lower()
            matched = sum(1 for t in expected_terms if t in top_text)
            term_hit_sum += matched / len(expected_terms)

    n = max(len(questions), 1)
    return {
        "mode": mode,
        "recall_at_1": recall_at_1 / n,
        "recall_at_3": recall_at_3 / n,
        "mrr": mrr_sum / n,
        "top1_term_coverage": term_hit_sum / n,
        "avg_latency_ms": sum(latencies_ms) / n,
    }


def run_benchmark(
    corpus_dir: Path = Path("data/sample"),
    dataset_path: Path = Path("evals/questions.json"),
    embedder_mode: str = "local",
) -> list[dict]:
    questions = json.loads(dataset_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="sec_rag_eval_") as tmp:
        settings = Settings(persist_dir=Path(tmp), collection_name="eval_bench", embedder=embedder_mode)
        retriever = HybridRetriever(settings=settings)
        chunks = load_directory(corpus_dir, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
        retriever.index_chunks(chunks)

        modes: list[SearchMode] = ["dense", "bm25", "hybrid", "hybrid_rerank"]
        rows = [evaluate_mode(retriever, questions, m) for m in modes]

        print(f"\nCorpus: {corpus_dir} ({len(chunks)} chunks) | Queries: {len(questions)} | Embedder: {retriever.embedder.name}\n")
        print(f"{'Mode':<15} | {'Recall@1':>8} | {'Recall@3':>8} | {'MRR':>6} | {'Top1 Terms':>10} | {'Avg ms':>7}")
        print("-" * 68)
        for r in rows:
            print(
                f"{r['mode']:<15} | {r['recall_at_1']:>7.0%} | {r['recall_at_3']:>7.0%} | "
                f"{r['mrr']:>6.3f} | {r['top1_term_coverage']:>9.0%} | {r['avg_latency_ms']:>7.2f}"
            )
        return rows


if __name__ == "__main__":
    run_benchmark()
