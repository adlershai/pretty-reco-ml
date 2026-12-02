"""Report analyst-memory neighbors for a small reviewed set.

Uses the same TextEncoder and AnalystMemoryIndex path as
POST /analyst-memory/search. Scores are cosine similarity. This script does
not decide whether an observation matches a memory.

Usage (from pretty-reco-ml, venv active):

    python -m evaluation.analyst_memory_eval
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from embeddings.analyst_memory import AnalystMemoryIndex
from embeddings.text_similarity import TextEncoder

DEFAULT_FIXTURE = Path(__file__).resolve().parent / "analyst_memory_fixture.json"


def load_fixture(path: Path = DEFAULT_FIXTURE) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("memories"), list):
        raise ValueError("INVALID_ANALYST_MEMORY_FIXTURE")
    return payload


def evaluate_fixture(path: Path = DEFAULT_FIXTURE, encoder: Any | None = None, top_k: int = 3) -> dict[str, Any]:
    fixture = load_fixture(path)
    encoder = encoder or TextEncoder()
    namespace = fixture.get("namespace") or {}
    app_key = str(namespace.get("app_key") or "rrai")
    worker_key = str(namespace.get("worker_key") or "reddit-analyst")
    with tempfile.TemporaryDirectory() as directory:
        index = AnalystMemoryIndex(directory, encoder)
        index.upsert(app_key, worker_key, list(fixture.get("memories") or []))
        probes = []
        for probe in fixture.get("probes") or []:
            found = index.search(app_key, worker_key, str(probe.get("query_text") or ""), top_k=top_k)
            probes.append(
                {
                    "id": probe.get("id"),
                    "kind": probe.get("kind"),
                    "neighbor_note": probe.get("neighbor_note"),
                    "results": found["results"],
                }
            )
        report = {
            "ok": True,
            "embedding_model": encoder.model_name,
            "score_kind": "cosine_similarity",
            "note": fixture.get("note"),
            "indexed": len(fixture.get("memories") or []),
            "probes": probes,
        }
        index.close()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyst memory retrieval readout")
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    report = evaluate_fixture(args.fixture, top_k=args.top_k)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["probes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
