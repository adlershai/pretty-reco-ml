"""Per-view combined SigLIP, category, and toe similarity.

Scores are combined on each catalog view first. A model score is the maximum
combined score across that model's views. Branch scores are not maximized
across views independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from embeddings.image_match import CatalogImage, l2_normalize
from embeddings.linear_projection import LinearProjection

CONFIGS = {
    "A": {"visual": 1.0, "category": 0.0, "toe": 0.0},
    "B": {"visual": 0.85, "category": 0.15, "toe": 0.0},
    "C": {"visual": 0.85, "category": 0.0, "toe": 0.15},
    "D": {"visual": 0.70, "category": 0.15, "toe": 0.15},
}


@dataclass(frozen=True)
class CombinedHit:
    rank: int
    model: str
    model_id: int | None
    score: float
    image_type: str
    visual: float
    category: float
    toe: float


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim == 1:
        return l2_normalize(array)
    if array.size == 0:
        return array.astype(np.float32, copy=False)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms == 0.0):
        raise ValueError("cannot L2-normalize an empty or non-finite vector")
    return (array / norms).astype(np.float32, copy=False)


def project_matrix(model: LinearProjection, matrix: np.ndarray) -> np.ndarray:
    """Apply a frozen projection and keep L2-normalized rows."""
    rows = normalize_rows(matrix)
    model.eval()
    with torch.no_grad():
        projected = model(torch.from_numpy(np.asarray(rows, dtype=np.float32))).cpu().numpy()
    return normalize_rows(projected)


def combine_view_score(
    visual: float,
    category: float,
    toe: float,
    weights: dict[str, float],
) -> float:
    return (
        float(weights["visual"]) * float(visual)
        + float(weights["category"]) * float(category)
        + float(weights["toe"]) * float(toe)
    )


def view_scores(
    query_visual: np.ndarray,
    query_category: np.ndarray,
    query_toe: np.ndarray,
    catalog_visual: np.ndarray,
    catalog_category: np.ndarray,
    catalog_toe: np.ndarray,
    weights: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    visual = catalog_visual @ np.asarray(query_visual, dtype=np.float32).reshape(-1)
    category = catalog_category @ np.asarray(query_category, dtype=np.float32).reshape(-1)
    toe = catalog_toe @ np.asarray(query_toe, dtype=np.float32).reshape(-1)
    combined = (
        float(weights["visual"]) * visual
        + float(weights["category"]) * category
        + float(weights["toe"]) * toe
    )
    return visual, category, toe, combined


def aggregate_combined(
    rows: Sequence[CatalogImage],
    visual: np.ndarray,
    category: np.ndarray,
    toe: np.ndarray,
    combined: np.ndarray,
) -> list[CombinedHit]:
    """One score per model: MAX(combined view score)."""
    best: dict[str, int] = {}
    for index, row in enumerate(rows):
        score = float(combined[index])
        current = best.get(row.model)
        if current is None or score > float(combined[current]):
            best[row.model] = index
    ranked = sorted(
        best.values(),
        key=lambda index: (-float(combined[index]), rows[index].model, rows[index].image_type),
    )
    hits = []
    for rank, index in enumerate(ranked, start=1):
        row = rows[index]
        hits.append(
            CombinedHit(
                rank=rank,
                model=row.model,
                model_id=row.model_id,
                score=float(combined[index]),
                image_type=row.image_type,
                visual=float(visual[index]),
                category=float(category[index]),
                toe=float(toe[index]),
            )
        )
    return hits


def rank_combined(
    query_visual: np.ndarray,
    query_category: np.ndarray,
    query_toe: np.ndarray,
    rows: Sequence[CatalogImage],
    catalog_visual: np.ndarray,
    catalog_category: np.ndarray,
    catalog_toe: np.ndarray,
    weights: dict[str, float],
) -> list[CombinedHit]:
    visual, category, toe, combined = view_scores(
        query_visual,
        query_category,
        query_toe,
        catalog_visual,
        catalog_category,
        catalog_toe,
        weights,
    )
    return aggregate_combined(rows, visual, category, toe, combined)


def independent_branch_max(
    rows: Sequence[CatalogImage],
    visual: np.ndarray,
    category: np.ndarray,
    toe: np.ndarray,
    weights: dict[str, float],
) -> dict[str, float]:
    """Forbidden aggregation, kept only so tests can show it differs."""
    best_visual: dict[str, float] = {}
    best_category: dict[str, float] = {}
    best_toe: dict[str, float] = {}
    for index, row in enumerate(rows):
        best_visual[row.model] = max(best_visual.get(row.model, float("-inf")), float(visual[index]))
        best_category[row.model] = max(best_category.get(row.model, float("-inf")), float(category[index]))
        best_toe[row.model] = max(best_toe.get(row.model, float("-inf")), float(toe[index]))
    return {
        model: combine_view_score(best_visual[model], best_category[model], best_toe[model], weights)
        for model in best_visual
    }


def isolation_errors(
    queries: Iterable[dict[str, Any]],
    *,
    validation_ids: set[int],
    holdout_ids: set[int],
    gallery_views: Iterable[str],
) -> list[str]:
    errors = []
    views = {str(view) for view in gallery_views}
    if "onfeet" in views:
        errors.append("gallery contains onfeet")
    seen: set[str] = set()
    for query in queries:
        query_id = str(query.get("query_id") or "")
        if query_id in seen:
            errors.append(f"duplicate query {query_id}")
        seen.add(query_id)
        try:
            model_id = int(query["model_id"])
        except (KeyError, TypeError, ValueError):
            errors.append(f"{query_id} missing model_id")
            continue
        if model_id not in validation_ids:
            errors.append(f"{query_id} model {model_id} is not in validation")
        if model_id in holdout_ids:
            errors.append(f"{query_id} model {model_id} is in holdout")
        if str(query.get("split") or "") != "validation":
            errors.append(f"{query_id} split is {query.get('split')}")
        if str(query.get("source") or "") != "onfeet":
            errors.append(f"{query_id} source is {query.get('source')}")
    return errors
