import numpy as np

from evaluation.negative_review import ViewVector
from evaluation.positive_review import SEED, audit, build_review, render_html, repeated_styles


def _vector(index: int) -> np.ndarray:
    array = np.zeros(4, dtype=np.float32)
    array[index % 4] = 1.0
    return array


def _model(model_id: int, category: str, toe: str, views: list[str] | None = None) -> dict:
    return {
        "model_id": model_id,
        "model": f"{model_id}_A",
        "category": category,
        "sub_category": category,
        "toe_shape": toe,
        "split": "train",
        "views": views or ["main", "pers"],
    }


def _pool() -> list[dict]:
    rows = []
    model_id = 1
    categories = ("Ballerinas", "Boots", "Heels", "Loafers", "Sandals", "Shoes")
    toes = ("pointed", "round", "square")
    for category in categories:
        for toe in toes:
            for _ in range(12):
                rows.append(_model(model_id, category, toe))
                model_id += 1
    return rows


def _embeddings(rows: list[dict], *, value: np.ndarray | None = None) -> dict:
    embeddings = {}
    for row in rows:
        model_id = int(row["model_id"])
        for view in row["views"]:
            vector = _vector(model_id) if value is None else value
            embeddings[(model_id, view)] = ViewVector(vector, f"https://example/{model_id}_{view}.jpg")
    return embeddings


def _ids(reviews):
    return [
        (review.projection, review.model_id, review.view, tuple(item.model_id for item in review.positives), tuple(item.view for item in review.positives))
        for review in reviews
    ]


def test_same_seed_repeats_and_cosine_does_not_change_the_draw():
    pool = _pool()
    first = build_review(pool, _embeddings(pool), seed=SEED)[0]
    second = build_review(pool, _embeddings(pool), seed=SEED)[0]
    identical = build_review(pool, _embeddings(pool, value=np.ones(4, dtype=np.float32)), seed=SEED)[0]
    assert _ids(first) == _ids(second) == _ids(identical)
    assert len(first) == 24
    assert sum(len(review.positives) for review in first) == 240


def test_positives_share_the_label_and_stay_inside_manifest_views():
    pool = _pool()
    reserved = _model(9001, "Heels", "pointed")
    reviews, shortages = build_review(pool, _embeddings(pool), seed=SEED)
    views = {int(row["model_id"]): set(row["views"]) for row in pool}
    audit(reviews, {9001}, views)
    assert shortages == []
    assert all(review.shortage == 0 for review in reviews)
    for review in reviews:
        assert review.model_id != 9001
        assert review.view in views[review.model_id]
        ids = [item.model_id for item in review.positives]
        assert len(ids) == len(set(ids)) == 10
        assert review.model_id not in ids
        for item in review.positives:
            assert item.view in views[item.model_id]
            if review.projection == "sub_category":
                assert item.category == review.category
            else:
                assert item.toe_shape == review.toe_shape
    assert reserved["model_id"] not in {review.model_id for review in reviews}


def test_a_short_class_is_reported_and_not_duplicated():
    rows = [_model(index, "Ballerinas", "round", views=["main"]) for index in range(1, 5)]
    rows.extend(_model(100 + index, "Boots", "pointed", views=["main"]) for index in range(20))
    reviews, anchor_shortages = build_review(rows, _embeddings(rows), seed=SEED)
    ballerina = [review for review in reviews if review.projection == "sub_category" and review.category == "Ballerinas"]
    assert len(ballerina) == 2
    assert all(review.shortage == 7 for review in ballerina)
    assert all(len({item.model_id for item in review.positives}) == len(review.positives) for review in ballerina)
    assert all(note["label"] != "Ballerinas" for note in anchor_shortages)


def test_repeated_base_designs_are_recorded_for_inspection():
    repeats = repeated_styles("49201_A", [])
    assert repeats == []
    from evaluation.positive_review import Positive

    positive = Positive(2, "49201_B", "Loafers", "Loafers", "square", "main", 0.2, "b")
    assert repeated_styles("49201_A", [positive]) == [{"style": "49201", "models": ["49201_A", "49201_B"]}]


def test_html_has_both_tabs_and_one_positive_grid():
    pool = _pool()
    reviews = build_review(pool, _embeddings(pool), seed=SEED)[0]
    page = render_html(
        reviews,
        {
            "seed": SEED,
            "anchor_count": len(reviews),
            "positive_count": 240,
            "missing_view_count": 0,
            "excluded_validation": 1,
            "excluded_held_out": 2,
        },
    )
    assert "Sub-category" in page and "Toe shape" in page
    assert page.count("Random positives") == 24
    assert "not used to choose" in page
