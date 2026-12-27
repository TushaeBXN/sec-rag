# sec-rag

Local-first hybrid RAG pipeline and FastAPI backend for security documentation. Built so any local AI agent can search a private library of security books, playbooks, and notes without uploading anything to the cloud.

## Why I built this

- **What was missing:** Plain vector search misses exact technical terms like `169.254.169.254`, `cap_setuid+ep`, or `dcount(UserPrincipalName)`. On the other hand, most RAG demos skip retrieval evals and ship with no way to prove whether chunking or reranking actually helped.
- **What I built:** A Python RAG pipeline using **ChromaDB** (dense vector search) + **Okapi BM25** (sparse keyword search) + **Reciprocal Rank Fusion (RRF)** + a lightweight **lexical/section reranker**, wrapped in a **FastAPI** server and CLI. Supports local **Ollama** embeddings (`nomic-embed-text`) and generation, with an offline deterministic embedder fallback for CI and air-gapped runs.
- **What I tested:** A 10-query retrieval eval harness comparing `dense`, `bm25`, `hybrid`, and `hybrid_rerank` side by side on `Recall@1`, `Recall@3`, `MRR`, top-1 term coverage, and query latency, plus pytest coverage for chunking, retrieval, and all API endpoints.
- **What it solved:** Fast, repeatable local retrieval over PDF/Markdown/text corpora with grounded citations and a clear separation between public sample docs (`data/sample/`) and private books (`data/private/`, gitignored).

## Benchmark (Sample Security Corpus)

Run with `sec-rag eval --corpus data/sample --dataset evals/questions.json --embedder local`:

| Mode | Recall@1 | Recall@3 | MRR | Top1 Terms | Avg ms |
|---|---:|---:|---:|---:|---:|
| `dense` | 90% | 100% | 0.950 | 90% | 0.34 |
| `bm25` | 100% | 100% | 1.000 | 100% | 0.19 |
| `hybrid` | 100% | 100% | 1.000 | 100% | 0.34 |
| `hybrid_rerank` | 100% | 100% | 1.000 | 100% | 0.44 |

## Quick Start

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Ingest the included open sample security docs
.venv/bin/sec-rag ingest data/sample --reset

# Search from the CLI
.venv/bin/sec-rag search "How to block SSRF against 169.254.169.254?"

# Run the retrieval eval benchmark
PYTHONPATH=. .venv/bin/sec-rag eval

# Run tests
.venv/bin/pytest -q
```

## Using Your Private Security Books Locally

`data/private/`, `*.pdf`, `*.epub`, and `chroma_db/` are all in `.gitignore` so private books never get committed.

```bash
# Point directly at your local Security-Books folder
.venv/bin/sec-rag ingest /path/to/Security-Books --reset --embedder auto

# Start the FastAPI backend (Swagger UI at http://127.0.0.1:8088/docs)
.venv/bin/sec-rag serve --port 8088
```

## API Endpoints

- `GET /health` : embedder info and indexed chunk count
- `POST /ingest` : ingest a local directory of `.pdf`, `.md`, and `.txt` files
- `POST /search` : run `dense`, `bm25`, `hybrid`, or `hybrid_rerank` retrieval
- `POST /ask` : retrieve top-k chunks and return grounded citations (synthesizes an answer via local Ollama if running, or falls back to the top grounded excerpt)
