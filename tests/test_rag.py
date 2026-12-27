"""Unit and API tests for sec-rag."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from evals.run_eval import run_benchmark
from sec_rag.config import Settings
from sec_rag.ingest import chunk_text, load_directory
from sec_rag.retriever import HybridRetriever


def test_chunk_text_preserves_section_and_overlap() -> None:
    text = "# Section One\n\n" + ("alpha beta gamma " * 40) + "\n\n## Section Two\n\n" + ("delta epsilon " * 40)
    chunks = chunk_text(text, source="doc.md", chunk_size=300, chunk_overlap=50)
    assert len(chunks) >= 3
    assert chunks[0].section == "Section One"
    assert any(c.section == "Section Two" for c in chunks)


def test_hybrid_retriever_finds_expected_doc(tmp_path: Path) -> None:
    sample_dir = Path(__file__).resolve().parent.parent / "data" / "sample"
    settings = Settings(persist_dir=tmp_path / "chroma", collection_name="test_sec", embedder="local")
    retriever = HybridRetriever(settings=settings)
    chunks = load_directory(sample_dir)
    assert retriever.index_chunks(chunks) > 0

    hits = retriever.search("block SSRF 169.254.169.254 IMDSv2", top_k=3, mode="hybrid_rerank")
    assert hits
    assert hits[0].source == "web_xss_ssrf_defense.md"


def test_eval_benchmark_passes_high_recall() -> None:
    root = Path(__file__).resolve().parent.parent
    rows = run_benchmark(
        corpus_dir=root / "data" / "sample",
        dataset_path=root / "evals" / "questions.json",
        embedder_mode="local",
    )
    hybrid = next(r for r in rows if r["mode"] == "hybrid_rerank")
    assert hybrid["recall_at_1"] >= 0.9
    assert hybrid["recall_at_3"] == 1.0


def test_fastapi_endpoints(tmp_path: Path, monkeypatch) -> None:
    import sec_rag.api as api_mod

    test_settings = Settings(persist_dir=tmp_path / "api_chroma", collection_name="api_test", embedder="local")
    monkeypatch.setattr(api_mod, "settings", test_settings)
    monkeypatch.setattr(api_mod, "retriever", HybridRetriever(settings=test_settings))

    client = TestClient(api_mod.app)
    sample_dir = str(Path(__file__).resolve().parent.parent / "data" / "sample")

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ingest = client.post("/ingest", json={"directory": sample_dir, "reset": True})
    assert r_ingest.status_code == 200
    assert r_ingest.json()["ingested_chunks"] > 0

    r_search = client.post("/search", json={"query": "Microsoft Sentinel KQL password spray", "top_k": 3})
    assert r_search.status_code == 200
    assert r_search.json()["results"][0]["source"] == "soc_incident_response.md"

    r_ask = client.post("/ask", json={"query": "What is BOLA?", "top_k": 2, "use_ollama": False})
    assert r_ask.status_code == 200
    assert len(r_ask.json()["citations"]) == 2
