"""
``reranker_applied`` / ``metadata.reranker_used`` report the actual rerank outcome,
not the config flag.

Offline: hybrid search and the cross-encoder are stubbed; no model load or network.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.retrieval.config import RetrievalConfig
from src.retrieval.models import (
    ChunkMetadata,
    IntentCategory,
    RankingPreset,
    RetrievalResult,
    RewriteCandidate,
    RewriteMode,
    RewriteResult,
    SearchResult,
)
from src.retrieval.pipeline import retrieve_from_rewrite


class _FakeCrossEncoder:
    """Scores candidates in reverse hybrid order so a real rerank is observable."""

    def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        return np.arange(len(pairs), dtype=float)


def _rewrite() -> RewriteResult:
    return RewriteResult(
        mode=RewriteMode.CONFIDENT,
        original_query="What helps brain fog?",
        rewrites=[RewriteCandidate(query="brain fog Long COVID", explanation="e", confidence=0.9)],
        intent=IntentCategory.TREATMENT,
    )


def _hybrid_hits(n: int = 4) -> list[SearchResult]:
    return [
        SearchResult(
            chunk_id=f"c{i}",
            text=f"Patient discussion text number {i} about brain fog.",
            hybrid_score=1.0 - i * 0.1,
            metadata=ChunkMetadata(
                chunk_id=f"c{i}",
                chunk_type="comment",
                permalink=f"/r/LongCovid/{i}",
                created_utc=1_700_000_000,
                comment_score=1,
                num_comments=2,
                link_id=f"t3_{i}",
            ),
        )
        for i in range(n)
    ]


def _cfg(*, enabled: bool) -> RetrievalConfig:
    cfg = RetrievalConfig()
    cfg.reranker.enabled = enabled
    return cfg


@pytest.fixture
def stub_retrieval_deps(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[SearchResult]]:
    hits = _hybrid_hits()
    monkeypatch.setattr("src.retrieval.pipeline.hybrid_search", lambda *a, **k: list(hits))
    monkeypatch.setattr("src.retrieval.reranker._load_model", lambda _name: _FakeCrossEncoder())
    yield hits


# ── Pipeline: RetrievalResult.reranker_applied ────────────────────────────────

def test_reranker_applied_true_when_scores_kept(stub_retrieval_deps: list[SearchResult]) -> None:
    result = retrieve_from_rewrite(_rewrite(), cfg=_cfg(enabled=True))

    assert result.reranker_enabled is True
    assert result.reranker_applied is True
    assert result.results
    assert all(r.rerank_score is not None for r in result.results)


def test_reranker_applied_false_on_latency_budget_fallback(
    stub_retrieval_deps: list[SearchResult],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ticks = iter([0.0, 10.0])  # predict() appears to take 10s, over the default 5s budget
    monkeypatch.setattr(
        "src.retrieval.reranker.time",
        SimpleNamespace(perf_counter=lambda: next(ticks)),
    )
    caplog.set_level(logging.WARNING, logger="retrieval.reranker")

    result = retrieve_from_rewrite(_rewrite(), cfg=_cfg(enabled=True))

    assert "exceeded latency budget" in caplog.text
    assert result.reranker_enabled is True
    assert result.reranker_applied is False
    assert result.results
    assert all(r.rerank_score is None for r in result.results)


def test_reranker_applied_false_when_disabled(stub_retrieval_deps: list[SearchResult]) -> None:
    result = retrieve_from_rewrite(_rewrite(), cfg=_cfg(enabled=False))

    assert result.reranker_enabled is False
    assert result.reranker_applied is False
    assert result.results


def test_reranker_applied_false_when_no_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.retrieval.pipeline.hybrid_search", lambda *a, **k: [])

    def _must_not_load(_name: str) -> object:
        raise AssertionError("cross-encoder must not load for empty input")

    monkeypatch.setattr("src.retrieval.reranker._load_model", _must_not_load)

    result = retrieve_from_rewrite(_rewrite(), cfg=_cfg(enabled=True))

    assert result.results == []
    assert result.reranker_applied is False


# ── API: metadata.reranker_used ───────────────────────────────────────────────

def _patch_api_pipeline(monkeypatch: pytest.MonkeyPatch, retrieval: RetrievalResult) -> None:
    monkeypatch.setattr("src.api.service.rewrite", lambda *a, **k: _rewrite())
    monkeypatch.setattr("src.api.service.retrieve_from_rewrite", lambda *a, **k: retrieval)
    monkeypatch.setattr(
        "src.api.service.generate_synthesis",
        lambda *a, **k: SimpleNamespace(
            answer="**Topic**\n\nPoint [1].\n\nDisclaimer.",
            metadata=SimpleNamespace(model="google/gemini-3-flash-preview"),
        ),
    )


@pytest.mark.parametrize(
    ("reranker_applied", "expected_log"),
    [
        pytest.param(True, "reranker_applied=True", id="applied"),
        pytest.param(False, "reranker_applied=False", id="budget_fallback"),
    ],
)
def test_api_reranker_used_reflects_outcome_not_config(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    reranker_applied: bool,
    expected_log: str,
) -> None:
    retrieval = RetrievalResult(
        query=_rewrite(),
        results=_hybrid_hits(1),
        preset=RankingPreset.MOST_RELEVANT,
        reranker_enabled=True,
        reranker_applied=reranker_applied,
        elapsed_ms=1.0,
    )
    _patch_api_pipeline(monkeypatch, retrieval)
    caplog.set_level(logging.INFO)

    r = client.post("/query", json={"query": "What helps brain fog?"})

    assert r.status_code == 200
    assert r.json()["metadata"]["reranker_used"] is reranker_applied
    stage_lines = [m for m in caplog.messages if m.startswith("query_stages")]
    assert any(expected_log in m and "outcome=success" in m for m in stage_lines)


def test_api_empty_retrieval_reports_reranker_not_used(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    retrieval = RetrievalResult(
        query=_rewrite(),
        results=[],
        preset=RankingPreset.MOST_RELEVANT,
        reranker_enabled=True,
        elapsed_ms=1.0,
    )
    _patch_api_pipeline(monkeypatch, retrieval)
    caplog.set_level(logging.INFO)

    r = client.post("/query", json={"query": "What helps brain fog?"})

    assert r.status_code == 200
    assert r.json()["metadata"]["reranker_used"] is False
    stage_lines = [m for m in caplog.messages if m.startswith("query_stages")]
    assert any(
        "reranker_applied=False" in m and "outcome=empty_retrieval" in m for m in stage_lines
    )
