"""Light helpers for experiment v4 screenshot set scoring. No encoder."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from evaluation.retrieval_cases import normalize_model_key
from evaluation.retrieval_diagnostic import HISTORICAL_TOP

SCREENSHOT_STRATA = frozenset({"website", "social", "screenshot_other"})


def load_screenshot_rows(path: Path) -> list[dict[str, str]]:
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig", newline="")))
    unique: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        if str(row.get("metrics_eligible") or "").lower() != "true":
            continue
        if str(row.get("stratum") or "") not in SCREENSHOT_STRATA:
            continue
        digest = str(row.get("image_sha256") or "")
        if not digest or digest in seen:
            continue
        seen.add(digest)
        unique.append(row)
    return unique


def in_pool(candidates: list[dict[str, Any]], expected: str | None) -> bool:
    needle = normalize_model_key(expected)
    if not needle:
        return False
    return any(normalize_model_key(hit.get("model")) == needle for hit in candidates[:HISTORICAL_TOP])


def verifier_outcome(decision: dict[str, Any], expected: str | None) -> str:
    if str(decision.get("status") or "") != "match":
        return "abstain"
    got = normalize_model_key((decision.get("match") or {}).get("model"))
    if got and got == normalize_model_key(expected):
        return "correct"
    return "false_accept"
