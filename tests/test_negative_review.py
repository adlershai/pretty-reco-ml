"""Negative-sampling review. No catalog download and no training."""

import random

import numpy as np

from evaluation.negative_review import (
    SEED,
    ViewVector,
    audit,
    build_review,
    render_html,
    training_pool,
)


def _vector(index: int) -> np.ndarray:
    array = np.zeros(8, dtype=np.float32)
    array[index % 8] = 1.0
    array[(index + 1) % 8] = 0.2
    return array / np.linalg.norm(array)


def _model(model_id: int, category: str, toe: str, split: str = "train") -> dict:
    return {
        "model_id": model_id,
        "model": f"M{model_id}",
        "category": category,
        "sub_category": category,
        "toe_shape": toe,
        "split": split,
        "views": ["main"],
    }


def _embeddings(rows: list[dict]) -> dict:
    embeddings = {}
    for row in rows:
        model_id = int(row["model_id"])
        embeddings[(model_id, "main")] = ViewVector(_vector(model_id), f"https://example/{model_id}.jpg")
    return embeddings


def _pool() -> list[dict]:
    rows = []
    categories = ("Ballerinas", "Boots", "Heels", "Loafers", "Sandals", "Shoes")
    toes = ("pointed", "round", "square")
    model_id = 1
    for category in categories:
        for toe in toes:
            for _ in range(40):
                rows.append(_model(model_id, category, toe))
                model_id += 1
    return rows


def test_training_pool_drops_validation_holdout_and_unknown_labels() -> None:
    rows = [
        _model(1, "Heels", "round"),
        _model(2, "Heels", "round", split="held_out"),
        _model(3, "Heels", "round"),
        _model(4, "Girls", "round"),
        _model(5, "Heels", ""),
    ]
    rows[4]["category"] = "Heels"
    rows[4]["toe_shape"] = None
    pool = training_pool(rows, validation_ids={3}, holdout_ids={2})
    assert [row["model_id"] for row in pool] == [1]


def test_review_excludes_reserved_models_and_does_not_repeat_a_negative() -> None:
    pool = _pool()
    reserved = _model(9001, "Heels", "pointed")
    holdout = _model(9002, "Heels", "square", split="held_out")
    rows = pool + [reserved, holdout]
    embeddings = _embeddings(rows)
    reviews, shortages = build_review(pool, embeddings, seed=SEED)
    assert shortages == []
    assert len(reviews) == 24
    assert sum(1 for review in reviews if review.projection == "sub_category") == 12
    assert sum(1 for review in reviews if review.projection == "toe_shape") == 12
    audit(reviews, {9001, 9002})
    for review in reviews:
        ids = [item.model_id for item in review.negatives]
        assert review.model_id not in ids
        assert len(ids) == len(set(ids)) == 50
        assert 9001 not in ids and 9002 not in ids
        hard = [item for item in review.negatives if item.band == "hard"]
        moderate = [item for item in review.negatives if item.band == "moderate"]
        random_rows = [item for item in review.negatives if item.band == "random"]
        assert [item.rank for item in hard] == list(range(1, 21))
        assert all(21 <= item.rank <= 100 for item in moderate)
        assert all(item.rank > 100 for item in random_rows)
        if review.projection == "sub_category":
            assert all(item.category != review.category for item in review.negatives)
        else:
            assert all(item.toe_shape != review.toe_shape for item in review.negatives)


def test_same_seed_repeats_and_toe_shape_prefers_the_same_category() -> None:
    pool = _pool()
    embeddings = _embeddings(pool)
    first, _ = build_review(pool, embeddings, seed=SEED)
    second, _ = build_review(pool, embeddings, seed=SEED)
    assert [review.model_id for review in first] == [review.model_id for review in second]
    assert [item.model_id for item in first[0].negatives] == [item.model_id for item in second[0].negatives]

    anchor = _model(1, "Boots", "round")
    same = _model(2, "Boots", "pointed")
    other = _model(3, "Heels", "pointed")
    normalized = {
        (1, "main"): ViewVector(np.array([1, 0, 0], dtype=np.float32), "https://example/1.jpg"),
        (2, "main"): ViewVector(np.array([0.6, 0.8, 0], dtype=np.float32), "https://example/2.jpg"),
        (3, "main"): ViewVector(np.array([0.99, 0.01, 0], dtype=np.float32), "https://example/3.jpg"),
    }
    for key, item in list(normalized.items()):
        normalized[key] = ViewVector(item.vector / np.linalg.norm(item.vector), item.url)
    from evaluation.negative_review import review_anchor

    ranked = review_anchor(
        anchor,
        "main",
        [anchor, same, other],
        normalized,
        projection="toe_shape",
        rng=random.Random(SEED),
    )
    assert ranked.negatives[0].model_id == 2
    assert ranked.negatives[0].same_category is True
    assert ranked.fallback_other_category["hard"] == 1
    assert ranked.shortages["hard"] == 18


def test_html_has_both_tabs_and_three_bands() -> None:
    reviews, _ = build_review(_pool(), _embeddings(_pool()), seed=SEED)
    page = render_html(
        reviews,
        {
            "seed": SEED,
            "anchor_count": len(reviews),
            "negative_count": 24 * 50,
            "missing_view_count": 0,
            "excluded_validation": 238,
            "excluded_held_out": 264,
            "coverage": {"by_category": {}, "by_toe_shape": {}},
        },
    )
    assert "Sub-category" in page and "Toe shape" in page
    assert page.count("<h3>Hard") == 24
    assert page.count("<h3>Moderate") == 24
    assert page.count("<h3>Random") == 24
    assert "9002" not in page
