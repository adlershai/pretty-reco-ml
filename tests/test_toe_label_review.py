import numpy as np

from evaluation.negative_review import ViewVector
from evaluation.toe_label_review import (
    CHECK_MODELS,
    CRITERIA,
    disagreeing_styles,
    render_html,
    round_square_pairs,
    style_code,
)


def test_style_code_uses_the_leading_number():
    assert style_code("49201_B") == "49201"
    assert style_code("51517_005") == "51517"
    assert style_code("35663.BIX") == "35663"


def test_disagreeing_styles_keep_only_mixed_labels():
    models = [
        {"model_id": 1, "model": "49201_A", "toe_shape": "square"},
        {"model_id": 2, "model": "49201_B", "toe_shape": "round"},
        {"model_id": 3, "model": "50000_A", "toe_shape": "round"},
        {"model_id": 4, "model": "50000_B", "toe_shape": "round"},
        {"model_id": 5, "model": "51517_004", "toe_shape": "round"},
    ]
    groups = disagreeing_styles(models)
    assert [row["model"] for row in groups[0]] == ["49201_A", "49201_B"]
    assert len(groups) == 1


def _unit(values: list[float]) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_round_square_pairs_skip_the_same_style_and_keep_score_order():
    def row(model_id, model, toe):
        return {"model_id": model_id, "model": model, "toe_shape": toe, "views": ["main"], "category": "Loafers"}

    models = [
        row(1, "100_A", "round"),
        row(2, "100_B", "square"),
        row(3, "200_A", "square"),
        row(4, "300_A", "square"),
    ]
    embeddings = {
        (1, "main"): ViewVector(_unit([1.0, 0.0]), "a"),
        (2, "main"): ViewVector(_unit([0.99, 0.14]), "b"),
        (3, "main"): ViewVector(_unit([0.8, 0.6]), "c"),
        (4, "main"): ViewVector(_unit([0.0, 1.0]), "d"),
    }
    pairs = round_square_pairs(models, embeddings, limit=2)
    assert [pair["square"]["model"] for pair in pairs] == ["200_A", "300_A"]
    assert pairs[0]["score"] > pairs[1]["score"]


def test_html_includes_the_criteria_and_named_cases():
    named = [
        {
            "model_id": 1,
            "model": code,
            "toe_shape": "round",
            "sub_category": "Ballerinas",
            "split": "train",
            "views": ["main", "pers"],
        }
        for code in CHECK_MODELS
    ]
    page = render_html(confirmed_note="stored corrections", named=named, groups=[], pairs=[], embeddings={})
    assert "soft square" in CRITERIA
    assert CRITERIA in page
    assert "high cosine is not a correction" in page
    for code in CHECK_MODELS:
        assert code in page
