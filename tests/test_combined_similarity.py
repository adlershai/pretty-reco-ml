"""Normalization, per-view combination, model aggregation, baseline, and split isolation."""

from __future__ import annotations

import numpy as np
import torch

from evaluation.issue28_cycle1 import association_decision
from evaluation.combined_similarity import (
    CONFIGS,
    aggregate_combined,
    combine_view_score,
    independent_branch_max,
    isolation_errors,
    normalize_rows,
    project_matrix,
    rank_combined,
    view_scores,
)
from evaluation.image_match import CatalogImage, aggregate_models_max, rank_catalog_images
from training.metric_projection import LinearProjection


def _row(model: str, view: str, vector: list[float], model_id: int) -> CatalogImage:
    array = normalize_rows(np.asarray(vector, dtype=np.float32))
    return CatalogImage(model=model, image_type=view, embedding=array, model_id=model_id)


def test_projection_rows_are_l2_normalized() -> None:
    model = LinearProjection(4, 3)
    matrix = np.eye(4, dtype=np.float32)
    projected = project_matrix(model, matrix)
    norms = np.linalg.norm(projected, axis=1)
    assert projected.shape == (4, 3)
    assert np.allclose(norms, np.ones_like(norms), atol=1e-5)


def test_combined_score_is_the_weighted_sum_on_one_view() -> None:
    score = combine_view_score(0.8, 0.4, 0.2, CONFIGS["D"])
    assert abs(score - (0.70 * 0.8 + 0.15 * 0.4 + 0.15 * 0.2)) < 1e-6


def test_model_score_is_max_combined_view_not_independent_branch_max() -> None:
    rows = [
        _row("X", "main", [1.0, 0.0], 1),
        _row("X", "side", [0.0, 1.0], 1),
    ]
    visual = np.asarray([0.9, 0.5], dtype=np.float32)
    category = np.asarray([0.1, 0.9], dtype=np.float32)
    toe = np.asarray([0.1, 0.9], dtype=np.float32)
    combined = np.asarray(
        [
            combine_view_score(0.9, 0.1, 0.1, CONFIGS["D"]),
            combine_view_score(0.5, 0.9, 0.9, CONFIGS["D"]),
        ],
        dtype=np.float32,
    )
    hits = aggregate_combined(rows, visual, category, toe, combined)
    forbidden = independent_branch_max(rows, visual, category, toe, CONFIGS["D"])
    assert len(hits) == 1
    assert hits[0].image_type == "main"
    assert abs(hits[0].score - float(combined[0])) < 1e-6
    assert forbidden["X"] > hits[0].score


def test_config_a_matches_siglip_max_view_ranking() -> None:
    rows = [
        _row("A", "main", [1.0, 0.0, 0.0], 1),
        _row("A", "side", [0.8, 0.2, 0.0], 1),
        _row("B", "main", [0.0, 1.0, 0.0], 2),
        _row("C", "main", [0.0, 0.0, 1.0], 3),
    ]
    visual = normalize_rows(np.stack([row.embedding for row in rows], axis=0))
    query = normalize_rows(np.asarray([0.9, 0.1, 0.0], dtype=np.float32))
    projected = visual.copy()
    hits = rank_combined(query, query, query, rows, visual, projected, projected, CONFIGS["A"])
    baseline = aggregate_models_max(rank_catalog_images(query, rows))
    assert [hit.model for hit in hits] == [hit.model for hit in baseline]
    assert [hit.image_type for hit in hits] == [hit.best_image_type for hit in baseline]


def test_split_isolation_rejects_holdout_and_indexed_onfeet() -> None:
    queries = [
        {
            "query_id": "onfeet:1",
            "source": "onfeet",
            "split": "validation",
            "model_id": 1,
        },
        {
            "query_id": "onfeet:2",
            "source": "onfeet",
            "split": "validation",
            "model_id": 2,
        },
    ]
    errors = isolation_errors(
        queries,
        validation_ids={1},
        holdout_ids={2},
        gallery_views=("main", "side", "onfeet"),
    )
    assert "gallery contains onfeet" in errors
    assert any("not in validation" in error for error in errors)
    assert any("in holdout" in error for error in errors)


def test_exact_filename_wins_when_the_other_spelling_is_a_different_model() -> None:
    accepted, status = association_decision(
        "40724.W",
        2494,
        {
            "status": "ambiguous",
            "model": "40724.W",
            "model_id": 2494,
            "matches": [
                {"model": "40724.W", "model_id": 2494},
                {"model": "40724_W", "model_id": 1828},
            ],
        },
    )
    assert accepted
    assert status == "exact_distinct_alias_spelling"
    rejected, _ = association_decision(
        "40724.W",
        2494,
        {"status": "alias", "model": "40724_W", "model_id": 1828, "matches": []},
    )
    assert not rejected


def test_view_scores_use_one_query_against_each_catalog_view() -> None:
    query = np.asarray([1.0, 0.0], dtype=np.float32)
    catalog = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    visual, category, toe, combined = view_scores(
        query,
        query,
        query,
        catalog,
        catalog,
        catalog,
        CONFIGS["B"],
    )
    assert np.allclose(visual, [1.0, 0.0])
    assert np.allclose(combined, 0.85 * visual + 0.15 * category)
    assert torch.isfinite(torch.tensor(combined)).all()
