"""Dual-path retrieval merge for experiment v5. No encoder."""

from __future__ import annotations

from typing import Any

from evaluation.retrieval_cases import normalize_model_key

PROD_TOP = 10
GPT_TOP = 10
MERGE_LIMIT = 16

MERGE_POLICY = (
    "Union of production SigLIP Top-10 and GPT-5.6-crop SigLIP Top-10, keyed by "
    "normalized SKU (. and _ equivalent). Production members keep their production "
    "order and raw catalog code. GPT-5.6-only models append in GPT-crop rank order "
    f"until {MERGE_LIMIT} total. Scores from the two crops are not comparable and "
    "are not used to re-rank production members. Primary verifier score is the "
    "production score when present, otherwise the GPT-crop score."
)


def _as_hit(hit: Any, rank: int) -> dict[str, Any]:
    if isinstance(hit, dict):
        return {
            "model": str(hit.get("model") or ""),
            "score": float(hit["score"]) if hit.get("score") is not None else None,
            "best_image_type": hit.get("best_image_type") or hit.get("view"),
            "model_id": hit.get("model_id"),
            "rank": int(hit.get("rank") or rank),
        }
    return {
        "model": str(hit.model),
        "score": float(hit.model_score),
        "best_image_type": hit.best_image_type,
        "model_id": hit.model_id,
        "rank": int(getattr(hit, "rank", rank) or rank),
    }


def merge_retrieval_paths(
    production_hits: list[Any],
    gpt56_hits: list[Any],
    *,
    prod_top: int = PROD_TOP,
    gpt_top: int = GPT_TOP,
    limit: int = MERGE_LIMIT,
) -> list[dict[str, Any]]:
    production = [_as_hit(hit, index + 1) for index, hit in enumerate(production_hits[:prod_top])]
    gpt56 = [_as_hit(hit, index + 1) for index, hit in enumerate(gpt56_hits[:gpt_top])]
    ordered: list[dict[str, Any]] = []
    by_key: dict[str, dict[str, Any]] = {}

    def add(hit: dict[str, Any], source: str, allow_new: bool) -> None:
        key = normalize_model_key(hit["model"])
        if not key:
            return
        existing = by_key.get(key)
        if existing is None:
            if not allow_new:
                return
            item = {
                "model": hit["model"],
                "score": hit["score"],
                "best_image_type": hit.get("best_image_type"),
                "model_id": hit.get("model_id"),
                "paths": [source],
                "prod_rank": hit["rank"] if source == "production" else None,
                "gpt56_rank": hit["rank"] if source == "gpt56" else None,
                "prod_score": hit["score"] if source == "production" else None,
                "gpt56_score": hit["score"] if source == "gpt56" else None,
            }
            by_key[key] = item
            ordered.append(item)
            return
        if source not in existing["paths"]:
            existing["paths"].append(source)
        if source == "gpt56":
            existing["gpt56_rank"] = hit["rank"]
            existing["gpt56_score"] = hit["score"]
        elif source == "production":
            existing["prod_rank"] = hit["rank"]
            existing["prod_score"] = hit["score"]
            existing["model"] = hit["model"]
            existing["score"] = hit["score"]
            existing["best_image_type"] = hit.get("best_image_type") or existing.get("best_image_type")
            existing["model_id"] = hit.get("model_id") or existing.get("model_id")

    for hit in production:
        add(hit, "production", allow_new=True)
    for hit in gpt56:
        add(hit, "gpt56", allow_new=len(ordered) < limit)
    return ordered


def expected_in_hits(hits: list[Any], expected: str | None, top: int | None = None) -> bool:
    needle = normalize_model_key(expected)
    if not needle:
        return False
    chosen = hits if top is None else hits[:top]
    return any(normalize_model_key(_as_hit(hit, index + 1)["model"]) == needle for index, hit in enumerate(chosen))


def merged_keys(merged: list[dict[str, Any]]) -> set[str]:
    return {normalize_model_key(item.get("model")) for item in merged if item.get("model")}
