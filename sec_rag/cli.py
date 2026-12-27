"""CLI entrypoint for sec-rag."""

from __future__ import annotations

import argparse
from pathlib import Path

from sec_rag.config import Settings
from sec_rag.ingest import load_directory
from sec_rag.retriever import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(prog="sec-rag", description="Local hybrid RAG for security docs")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest PDF/MD/TXT files from a directory")
    p_ingest.add_argument("directory", type=Path)
    p_ingest.add_argument("--reset", action="store_true", help="Reset collection before indexing")
    p_ingest.add_argument("--embedder", default=None, choices=["auto", "ollama", "local"])

    p_search = sub.add_parser("search", help="Query the indexed corpus")
    p_search.add_argument("query", type=str)
    p_search.add_argument("-k", "--top-k", type=int, default=5)
    p_search.add_argument(
        "--mode",
        default="hybrid_rerank",
        choices=["dense", "bm25", "hybrid", "hybrid_rerank"],
    )

    p_eval = sub.add_parser("eval", help="Run retrieval evaluation benchmark")
    p_eval.add_argument("--corpus", type=Path, default=Path("data/sample"))
    p_eval.add_argument("--dataset", type=Path, default=Path("evals/questions.json"))
    p_eval.add_argument("--embedder", default="local", choices=["auto", "ollama", "local"])

    p_serve = sub.add_parser("serve", help="Run the FastAPI server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8088)

    args = parser.parse_args()
    settings = Settings()

    if args.cmd == "ingest":
        if args.embedder:
            settings.embedder = args.embedder
        retriever = HybridRetriever(settings=settings)
        if args.reset:
            retriever.reset()
        chunks = load_directory(args.directory, settings.chunk_size, settings.chunk_overlap)
        n = retriever.index_chunks(chunks)
        print(f"Indexed {n} chunks from {args.directory} using {retriever.embedder.name} (total: {retriever.count()})")

    elif args.cmd == "search":
        retriever = HybridRetriever(settings=settings)
        hits = retriever.search(args.query, top_k=args.top_k, mode=args.mode)
        for i, h in enumerate(hits, start=1):
            print(f"\n[{i}] {h.source} (p.{h.page}) | score={h.final_score:.4f} (dense={h.dense_score:.3f}, bm25={h.bm25_score:.2f})")
            print(h.text[:350])

    elif args.cmd == "eval":
        from evals.run_eval import run_benchmark

        run_benchmark(corpus_dir=args.corpus, dataset_path=args.dataset, embedder_mode=args.embedder)

    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("sec_rag.api:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
