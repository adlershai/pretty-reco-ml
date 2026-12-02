"""Persistent analyst-memory index.

RRAI owns memory items. This module stores the derived documents and passage
vectors and searches one (app_key, worker_key) namespace at a time.

Pretty case memory (embeddings.pretty_memory) is a separate snapshot. Do not
mix its review weights, case keys, or current.json with this index.

Vectors are E5 passage embeddings. Search encodes the observation with the E5
query prefix. The encoder truncates each input at 512 tokens, so callers send
a compact memory document rather than observation history.

A partial upsert never deletes rows that were absent from the batch. Rebuild
only happens when a reconcile session is committed. Staging rows stay invisible
until that commit, and the swap is one SQLite transaction.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("pretty-reco-ml.analyst_memory")

DEFAULT_INDEX_DIR = "/home/ubuntu/analyst-memory"
ENCODE_BATCH = 64
MAX_BATCH = 200
MAX_TEXT_CHARS = 4000
_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_MEMORY_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_STATUS = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


class AnalystMemoryError(Exception):
    def __init__(self, code: str, status_code: int = 400) -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code


def index_dir(directory: str | None = None) -> Path:
    raw = directory or os.environ.get("ANALYST_MEMORY_INDEX_DIR") or DEFAULT_INDEX_DIR
    return Path(raw)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _require_key(value: str, code: str) -> str:
    text = str(value or "").strip()
    if not _KEY.fullmatch(text):
        raise AnalystMemoryError(code)
    return text


def _parse_item(raw: dict[str, Any]) -> dict[str, Any]:
    memory_id = str(raw.get("memory_id") or "").strip()
    if not _MEMORY_ID.fullmatch(memory_id):
        raise AnalystMemoryError("MEMORY_ID_REQUIRED")
    version = raw.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1 or version > 1_000_000:
        raise AnalystMemoryError("VERSION_REQUIRED")
    text = str(raw.get("text") or "").strip()
    if not text:
        raise AnalystMemoryError("TEXT_REQUIRED")
    if len(text) > MAX_TEXT_CHARS:
        raise AnalystMemoryError("TEXT_TOO_LONG")
    status = str(raw.get("status") or "").strip()
    if not _STATUS.fullmatch(status):
        raise AnalystMemoryError("STATUS_REQUIRED")
    first_seen = raw.get("first_seen")
    last_seen = raw.get("last_seen")
    return {
        "memory_id": memory_id,
        "version": version,
        "text": text,
        "text_hash": content_hash(text),
        "status": status,
        "first_seen": None if first_seen is None else str(first_seen),
        "last_seen": None if last_seen is None else str(last_seen),
    }


def _same_identity(left: Any, right: Any) -> bool:
    return (
        int(left["version"]) == int(right["version"])
        and str(left["text_hash"]) == str(right["text_hash"])
        and str(left["status"]) == str(right["status"])
        and left["first_seen"] == right["first_seen"]
        and left["last_seen"] == right["last_seen"]
    )


def _reject_regressive_stage(staged_rows: list[sqlite3.Row], live: dict[str, sqlite3.Row]) -> None:
    """A staged row must not roll a live memory backward or change one version's identity."""
    for row in staged_rows:
        current = live.get(str(row["memory_id"]))
        if current is None:
            continue
        staged_version = int(row["version"])
        live_version = int(current["version"])
        if staged_version < live_version:
            raise AnalystMemoryError("RECONCILE_STALE", 409)
        if staged_version == live_version and not _same_identity(row, current):
            raise AnalystMemoryError("RECONCILE_CONFLICT", 409)


def _reject_untracked_live(
    staged_rows: list[sqlite3.Row],
    live: dict[str, sqlite3.Row],
    baseline: dict[str, sqlite3.Row],
) -> None:
    """A full replacement may remove only rows that still match the begin snapshot."""
    staged_ids = {str(row["memory_id"]) for row in staged_rows}
    for memory_id, current in live.items():
        if memory_id in staged_ids:
            continue
        base = baseline.get(memory_id)
        if base is None or not _same_identity(base, current):
            raise AnalystMemoryError("RECONCILE_CHANGED", 409)


def _classify(existing: sqlite3.Row | None, item: dict[str, Any]) -> str:
    if existing is None:
        return "created"
    if item["version"] < int(existing["version"]):
        return "rejected_stale"
    if item["version"] == int(existing["version"]):
        return "unchanged" if _same_identity(item, existing) else "rejected_conflict"
    if item["text_hash"] != str(existing["text_hash"]):
        return "updated"
    return "metadata"


class AnalystMemoryIndex:
    def __init__(self, directory: str | None, encoder: Any) -> None:
        self.encoder = encoder
        self.directory = index_dir(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "index.sqlite"
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._migrate()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _migrate(self) -> None:
        self._conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS items (
              app_key TEXT NOT NULL,
              worker_key TEXT NOT NULL,
              memory_id TEXT NOT NULL,
              version INTEGER NOT NULL,
              text TEXT NOT NULL,
              text_hash TEXT NOT NULL,
              status TEXT NOT NULL,
              first_seen TEXT,
              last_seen TEXT,
              embedding_model TEXT NOT NULL,
              embedding_dimension INTEGER NOT NULL,
              vector BLOB NOT NULL,
              updated_at TEXT NOT NULL,
              PRIMARY KEY (app_key, worker_key, memory_id)
            );
            CREATE INDEX IF NOT EXISTS items_namespace ON items(app_key, worker_key, status);
            CREATE TABLE IF NOT EXISTS reconcile_sessions (
              id TEXT PRIMARY KEY,
              app_key TEXT NOT NULL,
              worker_key TEXT NOT NULL,
              created_at TEXT NOT NULL,
              baseline_ready INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS reconcile_baseline (
              session_id TEXT NOT NULL,
              memory_id TEXT NOT NULL,
              version INTEGER NOT NULL,
              text_hash TEXT NOT NULL,
              status TEXT NOT NULL,
              first_seen TEXT,
              last_seen TEXT,
              PRIMARY KEY (session_id, memory_id)
            );
            CREATE TABLE IF NOT EXISTS reconcile_items (
              session_id TEXT NOT NULL,
              memory_id TEXT NOT NULL,
              version INTEGER NOT NULL,
              text TEXT NOT NULL,
              text_hash TEXT NOT NULL,
              status TEXT NOT NULL,
              first_seen TEXT,
              last_seen TEXT,
              PRIMARY KEY (session_id, memory_id)
            );
            """
        )
        session_columns = {str(row[1]) for row in self._conn.execute("PRAGMA table_info(reconcile_sessions)")}
        if "baseline_ready" not in session_columns:
            self._conn.execute(
                "ALTER TABLE reconcile_sessions ADD COLUMN baseline_ready INTEGER NOT NULL DEFAULT 0"
            )

    def _model_name(self) -> str:
        return str(getattr(self.encoder, "model_name", "") or "")

    def _encode_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), ENCODE_BATCH):
            chunk = self.encoder.encode(texts[start : start + ENCODE_BATCH], prefix="passage")
            chunks.append(np.asarray(chunk, dtype=np.float32))
        return np.vstack(chunks)

    def _namespace_models(self, app_key: str, worker_key: str) -> list[sqlite3.Row]:
        return list(
            self._conn.execute(
                """
                SELECT DISTINCT embedding_model, embedding_dimension
                FROM items
                WHERE app_key = ? AND worker_key = ?
                """,
                (app_key, worker_key),
            )
        )

    def _assert_compatible(self, app_key: str, worker_key: str, dimension: int | None = None) -> None:
        found = self._namespace_models(app_key, worker_key)
        if not found:
            return
        model = self._model_name()
        if len(found) != 1 or str(found[0]["embedding_model"]) != model:
            raise AnalystMemoryError("MODEL_MISMATCH", 409)
        stored = int(found[0]["embedding_dimension"])
        if dimension is not None and stored != dimension:
            raise AnalystMemoryError("MODEL_MISMATCH", 409)

    def _load_map(self, app_key: str, worker_key: str, memory_ids: list[str]) -> dict[str, sqlite3.Row]:
        if not memory_ids:
            return {}
        found: dict[str, sqlite3.Row] = {}
        for start in range(0, len(memory_ids), 200):
            chunk = memory_ids[start : start + 200]
            marks = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"""
                SELECT memory_id, version, text_hash, status, first_seen, last_seen,
                       embedding_model, embedding_dimension, vector
                FROM items
                WHERE app_key = ? AND worker_key = ? AND memory_id IN ({marks})
                """,
                (app_key, worker_key, *chunk),
            )
            for row in rows:
                found[str(row["memory_id"])] = row
        return found

    def upsert(self, app_key: str, worker_key: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        app_key = _require_key(app_key, "APP_KEY_REQUIRED")
        worker_key = _require_key(worker_key, "WORKER_KEY_REQUIRED")
        if not items:
            raise AnalystMemoryError("ITEMS_REQUIRED")
        if len(items) > MAX_BATCH:
            raise AnalystMemoryError("BATCH_TOO_LARGE")
        parsed = [_parse_item(item) for item in items]
        ids = [item["memory_id"] for item in parsed]
        if len(ids) != len(set(ids)):
            raise AnalystMemoryError("DUPLICATE_MEMORY_ID")

        with self._lock:
            self._assert_compatible(app_key, worker_key)
            existing = self._load_map(app_key, worker_key, ids)
            plan: list[dict[str, Any]] = []
            encode_at: list[int] = []
            encode_texts: list[str] = []
            for item in parsed:
                action = _classify(existing.get(item["memory_id"]), item)
                if action in {"created", "updated"}:
                    encode_at.append(len(plan))
                    encode_texts.append(item["text"])
                plan.append({"item": item, "action": action, "row": existing.get(item["memory_id"])})

            vectors = self._encode_passages(encode_texts)
            dimension = int(vectors.shape[1]) if vectors.size else None
            if dimension is not None:
                self._assert_compatible(app_key, worker_key, dimension)
            model = self._model_name()
            if dimension is None:
                stored = self._namespace_models(app_key, worker_key)
                dimension = int(stored[0]["embedding_dimension"]) if stored else 0

            now = _utcnow()
            results: list[dict[str, Any]] = []
            vector_index = 0
            try:
                self._conn.execute("BEGIN")
                for entry in plan:
                    item = entry["item"]
                    action = str(entry["action"])
                    encoded = action in {"created", "updated"}
                    vector = vectors[vector_index] if encoded else None
                    if encoded:
                        vector_index += 1
                    if action in {"rejected_stale", "rejected_conflict"}:
                        row = entry["row"]
                        results.append(
                            {
                                "memory_id": item["memory_id"],
                                "version": item["version"],
                                "indexed_version": int(row["version"]) if row is not None else None,
                                "action": action,
                                "encoded": False,
                            }
                        )
                        continue
                    if action == "unchanged":
                        results.append(
                            {
                                "memory_id": item["memory_id"],
                                "version": item["version"],
                                "indexed_version": item["version"],
                                "action": action,
                                "encoded": False,
                            }
                        )
                        continue
                    if action == "metadata":
                        self._conn.execute(
                            """
                            UPDATE items
                            SET version = ?, status = ?, first_seen = ?, last_seen = ?, updated_at = ?
                            WHERE app_key = ? AND worker_key = ? AND memory_id = ?
                            """,
                            (
                                item["version"],
                                item["status"],
                                item["first_seen"],
                                item["last_seen"],
                                now,
                                app_key,
                                worker_key,
                                item["memory_id"],
                            ),
                        )
                    else:
                        assert vector is not None
                        self._conn.execute(
                            """
                            INSERT INTO items (
                              app_key, worker_key, memory_id, version, text, text_hash, status,
                              first_seen, last_seen, embedding_model, embedding_dimension, vector, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(app_key, worker_key, memory_id) DO UPDATE SET
                              version = excluded.version,
                              text = excluded.text,
                              text_hash = excluded.text_hash,
                              status = excluded.status,
                              first_seen = excluded.first_seen,
                              last_seen = excluded.last_seen,
                              embedding_model = excluded.embedding_model,
                              embedding_dimension = excluded.embedding_dimension,
                              vector = excluded.vector,
                              updated_at = excluded.updated_at
                            """,
                            (
                                app_key,
                                worker_key,
                                item["memory_id"],
                                item["version"],
                                item["text"],
                                item["text_hash"],
                                item["status"],
                                item["first_seen"],
                                item["last_seen"],
                                model,
                                int(vector.shape[0]),
                                vector.astype(np.float32).tobytes(),
                                now,
                            ),
                        )
                    results.append(
                        {
                            "memory_id": item["memory_id"],
                            "version": item["version"],
                            "indexed_version": item["version"],
                            "action": action,
                            "encoded": encoded,
                        }
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        logger.info(
            "analyst memory upsert app=%s worker=%s items=%s",
            app_key,
            worker_key,
            len(results),
        )
        return self._envelope(results, dimension or 0)

    def search(
        self,
        app_key: str,
        worker_key: str,
        query_text: str,
        top_k: int = 10,
        status: str | None = None,
    ) -> dict[str, Any]:
        app_key = _require_key(app_key, "APP_KEY_REQUIRED")
        worker_key = _require_key(worker_key, "WORKER_KEY_REQUIRED")
        query = str(query_text or "").strip()
        if not query:
            raise AnalystMemoryError("QUERY_REQUIRED")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1 or top_k > 100:
            raise AnalystMemoryError("TOP_K_INVALID")
        wanted = str(status or "").strip() or None
        if wanted is not None and not _STATUS.fullmatch(wanted):
            raise AnalystMemoryError("STATUS_INVALID")

        with self._lock:
            total = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM items WHERE app_key = ? AND worker_key = ?",
                    (app_key, worker_key),
                ).fetchone()["n"]
            )
            self._assert_compatible(app_key, worker_key)
            sql = """
                SELECT memory_id, version, status, embedding_model, embedding_dimension, vector
                FROM items
                WHERE app_key = ? AND worker_key = ?
            """
            params: list[Any] = [app_key, worker_key]
            if wanted is not None:
                sql += " AND status = ?"
                params.append(wanted)
            rows = list(self._conn.execute(sql, params))

        query_vector = np.asarray(self.encoder.encode([query], prefix="query")[0], dtype=np.float32).reshape(-1)
        if rows:
            stored_dim = int(rows[0]["embedding_dimension"])
            if stored_dim != int(query_vector.shape[0]) or str(rows[0]["embedding_model"]) != self._model_name():
                raise AnalystMemoryError("MODEL_MISMATCH", 409)
            matrix = np.vstack(
                [np.frombuffer(row["vector"], dtype=np.float32).copy() for row in rows]
            )
            if matrix.shape[1] != query_vector.shape[0]:
                raise AnalystMemoryError("MODEL_MISMATCH", 409)
            q_norm = float(np.linalg.norm(query_vector))
            if q_norm == 0.0:
                raise AnalystMemoryError("ZERO_VECTOR")
            query_vector = query_vector / q_norm
            norms = np.linalg.norm(matrix, axis=1)
            safe = np.where(norms == 0.0, 1.0, norms)
            scores = matrix.dot(query_vector) / safe
            scores = np.where(norms == 0.0, -1.0, scores)
            order = sorted(
                range(len(rows)),
                key=lambda index: (-float(scores[index]), str(rows[index]["memory_id"])),
            )
            chosen = order[:top_k]
            results = [
                {
                    "memory_id": str(rows[index]["memory_id"]),
                    "version": int(rows[index]["version"]),
                    "status": str(rows[index]["status"]),
                    "rank": rank,
                    "score": float(scores[index]),
                }
                for rank, index in enumerate(chosen, start=1)
            ]
            dimension = stored_dim
        else:
            results = []
            dimension = int(query_vector.shape[0])

        return {
            "embedding_model": self._model_name(),
            "embedding_dimension": dimension,
            "app_key": app_key,
            "worker_key": worker_key,
            "indexed": total,
            "searched": len(rows),
            "input_truncation": "e5_max_512_tokens",
            "score_kind": "cosine_similarity",
            "results": results,
        }

    def status(self, app_key: str | None = None, worker_key: str | None = None) -> dict[str, Any]:
        clauses = ["1 = 1"]
        params: list[Any] = []
        if app_key:
            clauses.append("app_key = ?")
            params.append(_require_key(app_key, "APP_KEY_REQUIRED"))
        if worker_key:
            clauses.append("worker_key = ?")
            params.append(_require_key(worker_key, "WORKER_KEY_REQUIRED"))
        where = " AND ".join(clauses)
        with self._lock:
            rows = list(
                self._conn.execute(
                    f"""
                    SELECT app_key, worker_key, status, embedding_model, embedding_dimension, COUNT(*) AS n
                    FROM items
                    WHERE {where}
                    GROUP BY app_key, worker_key, status, embedding_model, embedding_dimension
                    ORDER BY app_key, worker_key, status
                    """,
                    params,
                )
            )
            open_reconciles = int(
                self._conn.execute("SELECT COUNT(*) AS n FROM reconcile_sessions").fetchone()["n"]
            )
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            key = (str(row["app_key"]), str(row["worker_key"]))
            bucket = grouped.get(key)
            if bucket is None:
                bucket = {
                    "app_key": key[0],
                    "worker_key": key[1],
                    "count": 0,
                    "by_status": {},
                    "embedding_model": str(row["embedding_model"]),
                    "embedding_dimension": int(row["embedding_dimension"]),
                    "model_compatible": str(row["embedding_model"]) == self._model_name(),
                }
                grouped[key] = bucket
            count = int(row["n"])
            bucket["count"] += count
            bucket["by_status"][str(row["status"])] = count
        return {
            "embedding_model": self._model_name(),
            "namespaces": list(grouped.values()),
            "open_reconciles": open_reconciles,
        }

    def begin_reconcile(self, app_key: str, worker_key: str) -> dict[str, Any]:
        app_key = _require_key(app_key, "APP_KEY_REQUIRED")
        worker_key = _require_key(worker_key, "WORKER_KEY_REQUIRED")
        session_id = str(uuid.uuid4())
        with self._lock:
            try:
                self._conn.execute("BEGIN")
                self._conn.execute(
                    """
                    INSERT INTO reconcile_sessions (id, app_key, worker_key, created_at, baseline_ready)
                    VALUES (?, ?, ?, ?, 1)
                    """,
                    (session_id, app_key, worker_key, _utcnow()),
                )
                self._conn.execute(
                    """
                    INSERT INTO reconcile_baseline (
                      session_id, memory_id, version, text_hash, status, first_seen, last_seen
                    )
                    SELECT ?, memory_id, version, text_hash, status, first_seen, last_seen
                    FROM items
                    WHERE app_key = ? AND worker_key = ?
                    """,
                    (session_id, app_key, worker_key),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return {"reconcile_id": session_id, "app_key": app_key, "worker_key": worker_key}

    def stage_reconcile(self, session_id: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        session = self._session(session_id)
        if not items:
            raise AnalystMemoryError("ITEMS_REQUIRED")
        if len(items) > MAX_BATCH:
            raise AnalystMemoryError("BATCH_TOO_LARGE")
        parsed = [_parse_item(item) for item in items]
        with self._lock:
            try:
                self._conn.execute("BEGIN")
                for item in parsed:
                    self._conn.execute(
                        """
                        INSERT INTO reconcile_items (
                          session_id, memory_id, version, text, text_hash, status, first_seen, last_seen
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(session_id, memory_id) DO UPDATE SET
                          version = excluded.version,
                          text = excluded.text,
                          text_hash = excluded.text_hash,
                          status = excluded.status,
                          first_seen = excluded.first_seen,
                          last_seen = excluded.last_seen
                        """,
                        (
                            session["id"],
                            item["memory_id"],
                            item["version"],
                            item["text"],
                            item["text_hash"],
                            item["status"],
                            item["first_seen"],
                            item["last_seen"],
                        ),
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            staged = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM reconcile_items WHERE session_id = ?",
                    (session["id"],),
                ).fetchone()["n"]
            )
        return {"reconcile_id": session["id"], "staged": staged}

    def commit_reconcile(self, session_id: str, expected_count: int) -> dict[str, Any]:
        if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count < 0:
            raise AnalystMemoryError("EXPECTED_COUNT_REQUIRED")
        session = self._session(session_id)
        app_key = str(session["app_key"])
        worker_key = str(session["worker_key"])
        with self._lock:
            staged_rows = list(
                self._conn.execute(
                    """
                    SELECT memory_id, version, text, text_hash, status, first_seen, last_seen
                    FROM reconcile_items
                    WHERE session_id = ?
                    ORDER BY memory_id
                    """,
                    (session["id"],),
                )
            )
            if len(staged_rows) != expected_count:
                raise AnalystMemoryError("RECONCILE_COUNT_MISMATCH", 409)
            live = {
                str(row["memory_id"]): row
                for row in self._conn.execute(
                    """
                    SELECT memory_id, version, text_hash, status, first_seen, last_seen,
                           embedding_model, embedding_dimension, vector
                    FROM items
                    WHERE app_key = ? AND worker_key = ?
                    """,
                    (app_key, worker_key),
                )
            }
            _reject_regressive_stage(staged_rows, live)
            if int(session["baseline_ready"] or 0) != 1:
                raise AnalystMemoryError("RECONCILE_CHANGED", 409)
            baseline = {
                str(row["memory_id"]): row
                for row in self._conn.execute(
                    """
                    SELECT memory_id, version, text_hash, status, first_seen, last_seen
                    FROM reconcile_baseline
                    WHERE session_id = ?
                    """,
                    (session["id"],),
                )
            }
            _reject_untracked_live(staged_rows, live, baseline)
            model = self._model_name()
            encode_texts: list[str] = []
            encode_ids: list[str] = []
            reused: dict[str, tuple[bytes, int]] = {}
            for row in staged_rows:
                memory_id = str(row["memory_id"])
                current = live.get(memory_id)
                if (
                    current is not None
                    and str(current["text_hash"]) == str(row["text_hash"])
                    and str(current["embedding_model"]) == model
                ):
                    reused[memory_id] = (bytes(current["vector"]), int(current["embedding_dimension"]))
                else:
                    encode_ids.append(memory_id)
                    encode_texts.append(str(row["text"]))
            vectors = self._encode_passages(encode_texts)
            fresh: dict[str, np.ndarray] = {}
            if encode_ids:
                if vectors.shape[0] != len(encode_ids):
                    raise AnalystMemoryError("ENCODE_FAILED", 500)
                for memory_id, vector in zip(encode_ids, vectors, strict=True):
                    fresh[memory_id] = np.asarray(vector, dtype=np.float32)
            dimension = int(vectors.shape[1]) if encode_ids else (next(iter(reused.values()))[1] if reused else 0)
            now = _utcnow()
            try:
                self._conn.execute("BEGIN")
                self._conn.execute(
                    "DELETE FROM items WHERE app_key = ? AND worker_key = ?",
                    (app_key, worker_key),
                )
                for row in staged_rows:
                    memory_id = str(row["memory_id"])
                    if memory_id in fresh:
                        blob = fresh[memory_id].astype(np.float32).tobytes()
                        item_dimension = int(fresh[memory_id].shape[0])
                    else:
                        blob, item_dimension = reused[memory_id]
                    self._conn.execute(
                        """
                        INSERT INTO items (
                          app_key, worker_key, memory_id, version, text, text_hash, status,
                          first_seen, last_seen, embedding_model, embedding_dimension, vector, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            app_key,
                            worker_key,
                            memory_id,
                            int(row["version"]),
                            str(row["text"]),
                            str(row["text_hash"]),
                            str(row["status"]),
                            row["first_seen"],
                            row["last_seen"],
                            model,
                            item_dimension,
                            blob,
                            now,
                        ),
                    )
                self._conn.execute("DELETE FROM reconcile_items WHERE session_id = ?", (session["id"],))
                self._conn.execute("DELETE FROM reconcile_baseline WHERE session_id = ?", (session["id"],))
                self._conn.execute("DELETE FROM reconcile_sessions WHERE id = ?", (session["id"],))
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        removed = len(set(live) - {str(row["memory_id"]) for row in staged_rows})
        logger.info(
            "analyst memory reconcile commit app=%s worker=%s indexed=%s removed=%s",
            app_key,
            worker_key,
            len(staged_rows),
            removed,
        )
        return {
            "reconcile_id": session["id"],
            "app_key": app_key,
            "worker_key": worker_key,
            "indexed": len(staged_rows),
            "encoded": len(fresh),
            "reused": len(reused),
            "removed": removed,
            "embedding_model": model,
            "embedding_dimension": dimension,
        }

    def abort_reconcile(self, session_id: str) -> dict[str, Any]:
        session = self._session(session_id)
        with self._lock:
            self._conn.execute("BEGIN")
            self._conn.execute("DELETE FROM reconcile_items WHERE session_id = ?", (session["id"],))
            self._conn.execute("DELETE FROM reconcile_baseline WHERE session_id = ?", (session["id"],))
            self._conn.execute("DELETE FROM reconcile_sessions WHERE id = ?", (session["id"],))
            self._conn.commit()
        return {"reconcile_id": session["id"], "aborted": True}

    def _session(self, session_id: str) -> sqlite3.Row:
        text = str(session_id or "").strip()
        if not text:
            raise AnalystMemoryError("RECONCILE_NOT_FOUND", 404)
        with self._lock:
            row = self._conn.execute(
                "SELECT id, app_key, worker_key, baseline_ready FROM reconcile_sessions WHERE id = ?",
                (text,),
            ).fetchone()
        if row is None:
            raise AnalystMemoryError("RECONCILE_NOT_FOUND", 404)
        return row

    def _envelope(self, results: list[dict[str, Any]], dimension: int) -> dict[str, Any]:
        return {
            "embedding_model": self._model_name(),
            "embedding_dimension": dimension,
            "input_truncation": "e5_max_512_tokens",
            "results": results,
        }
