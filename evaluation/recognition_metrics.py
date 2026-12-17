"""Retrieval metrics for the recognition baseline.

Recall is computed on in-catalog queries that were actually run. Out-of-catalog
cases and missing images stay out of that denominator. Verifier decisions are
scored separately.
"""

from __future__ import annotations

from typing import Any, Iterable


def model_code(candidate: Any) -> str:
    if isinstance(candidate, str):
        return candidate.strip()
    if isinstance(candidate, dict):
        return str(candidate.get("model") or "").strip()
    return ""


def rank_of(expected: str, candidates: Iterable[Any]) -> int | None:
    target = str(expected or "").strip()
    if not target:
        return None
    for index, candidate in enumerate(candidates, start=1):
        if model_code(candidate) == target:
            return index
    return None


def score_verifier(expected: str, decision: dict[str, Any] | None) -> str:
    if not decision:
        return "not_run"
    if decision.get("abstained") or not str(decision.get("model") or "").strip():
        return "abstained"
    if str(decision.get("model") or "").strip() == str(expected or "").strip():
        return "correct"
    return "false_accept"


def score_retrieval(
    *,
    expected: str,
    candidates: Iterable[Any],
    in_catalog: bool,
    ran: bool,
    expected_category: str | None = None,
    expected_toe: str | None = None,
    top_category: str | None = None,
    top_toe: str | None = None,
    verifier: dict[str, Any] | None = None,
) -> dict[str, Any]:
    listed = list(candidates)
    if not ran:
        outcome = "not_run"
        rank = None
    elif not in_catalog:
        outcome = "out_of_catalog"
        rank = None
    else:
        rank = rank_of(expected, listed)
        outcome = "hit" if rank else "miss"
    comparable = ran and in_catalog and bool(listed)
    category_mismatch = None
    toe_mismatch = None
    if comparable and expected_category and top_category:
        category_mismatch = top_category != expected_category
    if comparable and expected_toe and top_toe:
        toe_mismatch = top_toe != expected_toe
    return {
        "outcome": outcome,
        "rank": rank,
        "in_catalog": bool(in_catalog),
        "recall@1": bool(rank and rank <= 1),
        "recall@5": bool(rank and rank <= 5),
        "recall@10": bool(rank and rank <= 10),
        "category_mismatch": category_mismatch,
        "toe_shape_mismatch": toe_mismatch,
        "verifier": score_verifier(expected, verifier),
    }


def _rate(rows: list[dict[str, Any]], key: str) -> float | None:
    usable = [row for row in rows if row.get(key) is True or row.get(key) is False]
    if not usable:
        return None
    return sum(1 for row in usable if row[key] is True) / len(usable)


def summarize_queries(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one group. Catalog self-matches must already be excluded by the caller."""
    scored = [row for row in rows if row.get("outcome") in {"hit", "miss"}]
    out_of_catalog = sum(1 for row in rows if row.get("outcome") == "out_of_catalog")
    not_run = sum(1 for row in rows if row.get("outcome") == "not_run")
    attempted = len(scored) + out_of_catalog

    def recall(key: str) -> float | None:
        if not scored:
            return None
        return sum(1 for row in scored if row.get(key)) / len(scored)

    if scored:
        reciprocal = 0.0
        for row in scored:
            rank = row.get("rank")
            if rank:
                reciprocal += 1.0 / float(rank)
        mrr = reciprocal / len(scored)
    else:
        mrr = None
    verifier_rows = [row for row in rows if row.get("verifier") not in {None, "not_run"}]
    verifier_total = len(verifier_rows)

    def verifier_rate(status: str) -> float | None:
        if not verifier_total:
            return None
        return sum(1 for row in verifier_rows if row.get("verifier") == status) / verifier_total

    return {
        "queries": len(rows),
        "scored": len(scored),
        "out_of_catalog": out_of_catalog,
        "not_run": not_run,
        "coverage": (attempted / len(rows)) if rows else None,
        "primary_metric": "recall@10",
        "recall@1": recall("recall@1"),
        "recall@5": recall("recall@5"),
        "recall@10": recall("recall@10"),
        "mrr": mrr,
        "category_mismatch_rate": _rate(scored, "category_mismatch"),
        "toe_shape_mismatch_rate": _rate(scored, "toe_shape_mismatch"),
        "verifier": {
            "ran": verifier_total,
            "accuracy": verifier_rate("correct"),
            "abstention": verifier_rate("abstained"),
            "false_acceptance": verifier_rate("false_accept"),
        },
    }


def summarize_baseline(rows: list[dict[str, Any]]) -> dict[str, Any]:
    identity = [row for row in rows if row.get("counts_as_identity")]
    structural = [row for row in rows if row.get("source") == "catalog"]

    def grouped(subset: list[dict[str, Any]], field: str) -> dict[str, Any]:
        names = sorted({str(row.get(field) or "") for row in subset})
        return {name: summarize_queries([row for row in subset if str(row.get(field) or "") == name]) for name in names}

    return {
        "identity": summarize_queries(identity),
        "by_source": grouped(identity, "source"),
        "by_split": grouped(identity, "split"),
        "structural": summarize_queries(structural),
    }
