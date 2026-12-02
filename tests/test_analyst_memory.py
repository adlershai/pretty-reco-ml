"""Analyst-memory index: namespace isolation, versions, restart, and full-namespace search."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
from embeddings.analyst_memory import AnalystMemoryError, AnalystMemoryIndex


class AnalystEncoder:
    def __init__(self, name: str = "dummy-analyst") -> None:
        self.model_name = name
        self.embedding_dimension = 4
        self.passage_calls = 0
        self.last_prefix: str | None = None

    def encode(self, texts: list[str], *, prefix: str = "passage") -> Any:
        self.last_prefix = prefix
        if prefix == "passage":
            self.passage_calls += len(texts)
        rows = []
        for text in texts:
            lowered = text.lower()
            if "alpha signal" in lowered:
                rows.append([1.0, 0.0, 0.0, 0.0])
            elif "beta signal" in lowered:
                rows.append([0.0, 1.0, 0.0, 0.0])
            elif lowered.startswith("n="):
                number = int(lowered.split("=", 1)[1].split()[0])
                rows.append([1.0 if number == 7 else 0.0, 0.0, number / 10000.0, 1.0])
            else:
                rows.append([0.0, 0.0, 1.0, 0.0])
        return np.asarray(rows, dtype=np.float32)


def _item(memory_id: str, version: int, text: str, status: str = "open", **extra: Any) -> dict[str, Any]:
    body = {
        "memory_id": memory_id,
        "version": version,
        "text": text,
        "status": status,
        "first_seen": "2026-12-01T00:00:00Z",
        "last_seen": "2026-12-02T00:00:00Z",
    }
    body.update(extra)
    return body


def test_namespace_isolation_versions_metadata_and_restart(tmp_path: Any) -> None:
    encoder = AnalystEncoder()
    index = AnalystMemoryIndex(str(tmp_path), encoder)
    created = index.upsert(
        "rrai",
        "reddit-analyst",
        [
            _item("mem-alpha", 1, "Subject: Alpha signal\nAssessment: rising"),
            _item("mem-beta", 1, "Subject: Beta signal\nAssessment: falling", status="closed"),
        ],
    )
    assert [row["action"] for row in created["results"]] == ["created", "created"]
    assert encoder.last_prefix == "passage"
    encoded_after_create = encoder.passage_calls

    other = index.upsert(
        "rrai",
        "x-analyst",
        [_item("mem-alpha", 1, "Subject: Alpha signal\nAssessment: elsewhere")],
    )
    assert other["results"][0]["action"] == "created"

    found = index.search("rrai", "reddit-analyst", "alpha signal please", top_k=5)
    assert encoder.last_prefix == "query"
    assert found["searched"] == 2
    assert found["indexed"] == 2
    assert found["score_kind"] == "cosine_similarity"
    assert [row["memory_id"] for row in found["results"]] == ["mem-alpha", "mem-beta"]
    assert found["results"][0]["version"] == 1
    assert found["results"][0]["rank"] == 1

    closed = index.search("rrai", "reddit-analyst", "beta signal", status="closed")
    assert [row["memory_id"] for row in closed["results"]] == ["mem-beta"]
    assert closed["searched"] == 1

    retry = index.upsert(
        "rrai",
        "reddit-analyst",
        [_item("mem-alpha", 1, "Subject: Alpha signal\nAssessment: rising")],
    )
    assert retry["results"][0]["action"] == "unchanged"
    assert retry["results"][0]["encoded"] is False
    assert encoder.passage_calls == encoded_after_create + 1

    same_version = index.upsert(
        "rrai",
        "reddit-analyst",
        [_item("mem-alpha", 1, "Subject: Alpha signal\nAssessment: rising", status="closed")],
    )
    assert same_version["results"][0]["action"] == "rejected_conflict"
    assert encoder.passage_calls == encoded_after_create + 1
    assert index.search("rrai", "reddit-analyst", "alpha signal", status="open")["results"][0]["memory_id"] == "mem-alpha"

    metadata = index.upsert(
        "rrai",
        "reddit-analyst",
        [_item("mem-alpha", 2, "Subject: Alpha signal\nAssessment: rising", last_seen="2026-12-03T00:00:00Z")],
    )
    assert metadata["results"][0]["action"] == "metadata"
    assert metadata["results"][0]["encoded"] is False
    assert encoder.passage_calls == encoded_after_create + 1

    updated = index.upsert(
        "rrai",
        "reddit-analyst",
        [_item("mem-alpha", 3, "Subject: Alpha signal\nAssessment: reversed")],
    )
    assert updated["results"][0]["action"] == "updated"
    assert updated["results"][0]["encoded"] is True

    stale = index.upsert(
        "rrai",
        "reddit-analyst",
        [_item("mem-alpha", 1, "Subject: Alpha signal\nAssessment: old")],
    )
    assert stale["results"][0]["action"] == "rejected_stale"
    assert stale["results"][0]["indexed_version"] == 3

    conflict = index.upsert(
        "rrai",
        "reddit-analyst",
        [_item("mem-alpha", 3, "Subject: Alpha signal\nAssessment: different text")],
    )
    assert conflict["results"][0]["action"] == "rejected_conflict"
    assert conflict["results"][0]["indexed_version"] == 3

    still = index.search("rrai", "reddit-analyst", "alpha signal", top_k=1)
    assert still["results"][0]["memory_id"] == "mem-alpha"
    assert still["results"][0]["version"] == 3

    partial = index.upsert(
        "rrai",
        "reddit-analyst",
        [_item("mem-beta", 2, "Subject: Beta signal\nAssessment: still closed", status="closed")],
    )
    assert partial["results"][0]["action"] == "updated"
    survived = index.search("rrai", "reddit-analyst", "alpha signal", top_k=5)
    assert {row["memory_id"] for row in survived["results"]} == {"mem-alpha", "mem-beta"}

    index.close()
    restored = AnalystMemoryIndex(str(tmp_path), encoder)
    again = restored.search("rrai", "reddit-analyst", "alpha signal", top_k=1)
    assert again["results"][0]["memory_id"] == "mem-alpha"
    assert again["results"][0]["version"] == 3
    assert again["indexed"] == 2
    restored.close()


def test_reconcile_is_atomic_and_partial_upsert_does_not_delete(tmp_path: Any) -> None:
    encoder = AnalystEncoder()
    index = AnalystMemoryIndex(str(tmp_path), encoder)
    index.upsert(
        "rrai",
        "reddit-analyst",
        [
            _item("keep", 1, "Subject: Alpha signal"),
            _item("drop", 1, "Subject: Beta signal"),
        ],
    )
    begun = index.begin_reconcile("rrai", "reddit-analyst")
    staged = index.stage_reconcile(
        begun["reconcile_id"],
        [_item("keep", 1, "Subject: Alpha signal"), _item("fresh", 1, "Subject: other note")],
    )
    assert staged["staged"] == 2
    hidden = index.search("rrai", "reddit-analyst", "other note", top_k=5)
    assert {row["memory_id"] for row in hidden["results"]} == {"keep", "drop"}

    index.abort_reconcile(begun["reconcile_id"])
    with pytest.raises(AnalystMemoryError) as aborted:
        index.commit_reconcile(begun["reconcile_id"], 2)
    assert aborted.value.code == "RECONCILE_NOT_FOUND"

    begun = index.begin_reconcile("rrai", "reddit-analyst")
    index.stage_reconcile(begun["reconcile_id"], [_item("keep", 1, "Subject: Alpha signal")])
    with pytest.raises(AnalystMemoryError) as mismatch:
        index.commit_reconcile(begun["reconcile_id"], 2)
    assert mismatch.value.code == "RECONCILE_COUNT_MISMATCH"
    assert index.search("rrai", "reddit-analyst", "beta", top_k=5)["indexed"] == 2

    advanced = index.upsert(
        "rrai",
        "reddit-analyst",
        [_item("keep", 2, "Subject: Alpha signal\nAssessment: newer")],
    )
    assert advanced["results"][0]["action"] == "updated"
    with pytest.raises(AnalystMemoryError) as stale_stage:
        index.commit_reconcile(begun["reconcile_id"], 1)
    assert stale_stage.value.code == "RECONCILE_STALE"
    assert index.search("rrai", "reddit-analyst", "alpha signal", top_k=1)["results"][0]["version"] == 2
    index.abort_reconcile(begun["reconcile_id"])

    begun = index.begin_reconcile("rrai", "reddit-analyst")
    index.stage_reconcile(
        begun["reconcile_id"],
        [_item("keep", 2, "Subject: Alpha signal\nAssessment: conflicting")],
    )
    with pytest.raises(AnalystMemoryError) as conflict_stage:
        index.commit_reconcile(begun["reconcile_id"], 1)
    assert conflict_stage.value.code == "RECONCILE_CONFLICT"
    assert index.search("rrai", "reddit-analyst", "alpha signal", top_k=1)["results"][0]["version"] == 2
    index.abort_reconcile(begun["reconcile_id"])

    begun = index.begin_reconcile("rrai", "reddit-analyst")
    index.stage_reconcile(begun["reconcile_id"], [_item("keep", 2, "Subject: Alpha signal\nAssessment: newer")])
    calls_before = encoder.passage_calls
    committed = index.commit_reconcile(begun["reconcile_id"], 1)
    assert committed["indexed"] == 1
    assert committed["removed"] == 1
    assert committed["reused"] == 1
    assert committed["encoded"] == 0
    assert encoder.passage_calls == calls_before
    left = index.search("rrai", "reddit-analyst", "alpha signal", top_k=5)
    assert [row["memory_id"] for row in left["results"]] == ["keep"]
    status = index.status(app_key="rrai", worker_key="reddit-analyst")
    assert status["namespaces"][0]["count"] == 1
    assert status["open_reconciles"] == 0
    index.close()


def test_commit_keeps_a_memory_added_after_staging_begins(tmp_path: Any) -> None:
    encoder = AnalystEncoder()
    index = AnalystMemoryIndex(str(tmp_path), encoder)
    index.upsert("rrai", "reddit-analyst", [_item("keep", 1, "Subject: Alpha signal")])
    begun = index.begin_reconcile("rrai", "reddit-analyst")
    index.upsert("rrai", "reddit-analyst", [_item("added", 1, "Subject: Beta signal")])
    index.stage_reconcile(begun["reconcile_id"], [_item("keep", 1, "Subject: Alpha signal")])
    with pytest.raises(AnalystMemoryError) as changed:
        index.commit_reconcile(begun["reconcile_id"], 1)
    assert changed.value.code == "RECONCILE_CHANGED"
    found = index.search("rrai", "reddit-analyst", "beta signal", top_k=5)
    assert {row["memory_id"] for row in found["results"]} == {"keep", "added"}
    index.abort_reconcile(begun["reconcile_id"])

    begun = index.begin_reconcile("rrai", "reddit-analyst")
    index.stage_reconcile(
        begun["reconcile_id"],
        [_item("keep", 1, "Subject: Alpha signal", status="closed"), _item("added", 1, "Subject: Beta signal")],
    )
    with pytest.raises(AnalystMemoryError) as conflict:
        index.commit_reconcile(begun["reconcile_id"], 2)
    assert conflict.value.code == "RECONCILE_CONFLICT"
    assert index.search("rrai", "reddit-analyst", "alpha signal", status="open")["results"][0]["memory_id"] == "keep"
    index.close()


def test_model_mismatch_blocks_mixed_vectors(tmp_path: Any) -> None:
    first = AnalystEncoder("model-a")
    index = AnalystMemoryIndex(str(tmp_path), first)
    index.upsert("rrai", "reddit-analyst", [_item("mem-alpha", 1, "Subject: Alpha signal")])
    index.close()

    second = AnalystEncoder("model-b")
    reopened = AnalystMemoryIndex(str(tmp_path), second)
    with pytest.raises(AnalystMemoryError) as mismatch:
        reopened.upsert("rrai", "reddit-analyst", [_item("mem-beta", 1, "Subject: Beta signal")])
    assert mismatch.value.code == "MODEL_MISMATCH"
    with pytest.raises(AnalystMemoryError):
        reopened.search("rrai", "reddit-analyst", "alpha signal")

    begun = reopened.begin_reconcile("rrai", "reddit-analyst")
    reopened.stage_reconcile(begun["reconcile_id"], [_item("mem-beta", 1, "Subject: Beta signal")])
    committed = reopened.commit_reconcile(begun["reconcile_id"], 1)
    assert committed["embedding_model"] == "model-b"
    found = reopened.search("rrai", "reddit-analyst", "beta signal", top_k=1)
    assert found["results"][0]["memory_id"] == "mem-beta"
    assert found["embedding_model"] == "model-b"
    reopened.close()


def test_search_reads_the_full_namespace_past_5000(tmp_path: Any) -> None:
    encoder = AnalystEncoder()
    index = AnalystMemoryIndex(str(tmp_path), encoder)
    batch: list[dict[str, Any]] = []
    for number in range(5001):
        batch.append(_item(f"m{number:05d}", 1, f"n={number} keep"))
        if len(batch) == 200:
            index.upsert("rrai", "reddit-analyst", batch)
            batch = []
    if batch:
        index.upsert("rrai", "reddit-analyst", batch)
    index.upsert("rrai", "x-analyst", [_item("other", 1, "n=7 keep")])

    found = index.search("rrai", "reddit-analyst", "n=7", top_k=5)
    assert found["indexed"] == 5001
    assert found["searched"] == 5001
    assert found["results"][0]["memory_id"] == "m00007"
    assert "other" not in {row["memory_id"] for row in found["results"]}
    index.close()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    monkeypatch.setenv("RECO_API_KEY", "test-key")
    monkeypatch.setenv("ANALYST_MEMORY_INDEX_DIR", str(tmp_path))
    monkeypatch.setattr(app_module, "TextEncoder", AnalystEncoder)
    monkeypatch.setattr(app_module, "VisionEncoder", AnalystEncoder)
    monkeypatch.setattr(app_module, "RecommenderService", _StubRecommender)
    with TestClient(app_module.app) as test_client:
        yield test_client


class _StubRecommender:
    model_version = "the_pretty_model_v1"
    dimension = 64

    @classmethod
    def load(cls, **_kwargs: Any) -> _StubRecommender:
        return cls()

    def recommend(self, model_code: str, *, limit: int = 100) -> list[dict[str, Any]]:
        return []


def test_concurrent_first_use_shares_one_index(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    created: list[int] = []
    started = threading.Event()
    release = threading.Event()

    class SlowIndex:
        def __init__(self, _directory: str | None, encoder: Any) -> None:
            created.append(1)
            self.encoder = encoder
            started.set()
            assert release.wait(2)

        def close(self) -> None:
            return None

    monkeypatch.setattr(app_module, "AnalystMemoryIndex", SlowIndex)
    monkeypatch.setenv("ANALYST_MEMORY_INDEX_DIR", str(tmp_path))
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(analyst_memory=None)))
    encoder = AnalystEncoder()
    errors: list[BaseException] = []

    def open_store() -> None:
        try:
            app_module._analyst_memory(request, encoder)
        except BaseException as exc:  # noqa: BLE001 - thread boundary
            errors.append(exc)

    first = threading.Thread(target=open_store)
    second = threading.Thread(target=open_store)
    first.start()
    assert started.wait(2)
    second.start()
    release.set()
    first.join(2)
    second.join(2)
    assert errors == []
    assert created == [1]
    assert request.app.state.analyst_memory.encoder is encoder


def test_http_contract_and_auth(client: TestClient) -> None:
    denied = client.post(
        "/analyst-memory/upsert",
        json={
            "app_key": "rrai",
            "worker_key": "reddit-analyst",
            "items": [_item("mem-alpha", 1, "Subject: Alpha signal")],
        },
    )
    assert denied.status_code == 401

    headers = {"X-API-Key": "test-key"}
    saved = client.post(
        "/analyst-memory/upsert",
        headers=headers,
        json={
            "app_key": "rrai",
            "worker_key": "reddit-analyst",
            "items": [_item("mem-alpha", 1, "Subject: Alpha signal")],
        },
    )
    assert saved.status_code == 200
    assert saved.json()["results"][0]["action"] == "created"

    found = client.post(
        "/analyst-memory/search",
        headers=headers,
        json={"app_key": "rrai", "worker_key": "reddit-analyst", "query_text": "alpha signal", "top_k": 3},
    )
    assert found.status_code == 200
    body = found.json()
    assert body["results"][0]["memory_id"] == "mem-alpha"
    assert body["searched"] == 1
    assert "embedding" not in body["results"][0]

    status = client.get("/analyst-memory/status", headers=headers, params={"app_key": "rrai"})
    assert status.status_code == 200
    assert status.json()["namespaces"][0]["count"] == 1

    pretty = client.post(
        "/similarity/text",
        headers=headers,
        json={
            "query_text": "order",
            "candidates": [{"id": "a", "embedding": [1.0, 0.0, 0.0, 0.0]}],
            "top": 1,
        },
    )
    assert pretty.status_code == 200
