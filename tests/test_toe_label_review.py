import numpy as np

from evaluation.negative_review import ViewVector
from evaluation.toe_label_review import (
    CHECK_MODELS,
    CRITERIA,
    SIMILARITY_NOTE,
    STYLE_GROUP_NOTE,
    confirmation_note,
    confirmation_report,
    disagreeing_styles,
    normalize_decisions,
    render_decisions_csv,
    render_html,
    round_square_pairs,
    style_code,
    verified_notes,
    write_decisions,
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


def _catalog_row(model, toe, category="Loafers"):
    return {
        "model": model,
        "toe_shape": toe,
        "sub_category": category,
        "category": category,
        "split": "train",
    }


def test_confirmations_follow_the_stored_labels_and_flag_a_mismatch():
    models = [
        _catalog_row("49201_B", "square"),
        _catalog_row("43283_EM", "pointed", "Loafers"),
        _catalog_row("52026_005", "square", "Ballerinas"),
        _catalog_row("51517_005", "round", "Ballerinas"),
        _catalog_row("52199_002", "round", "Ballerinas"),
        _catalog_row("51517_004", "round", "Ballerinas"),
    ]
    report = confirmation_report(models, {"49201_B": "manual"})
    assert [check["ok"] for check in report["checks"]] == [True, True]
    assert confirmation_note(report).startswith("49201_B toe_shape is square and toe_shape_source is manual.")
    assert "52026_005 toe square" in confirmation_note(report)
    assert verified_notes(report)["49201_B"] == "source manual"

    mismatched = confirmation_report(
        [_catalog_row("49201_B", "round"), _catalog_row("43283_EM", "pointed", "Ballerinas")],
        {"49201_B": "auto"},
    )
    assert all(check["ok"] is False for check in mismatched["checks"])
    note = confirmation_note(mismatched)
    assert "Discrepancy: 49201_B:" in note
    assert "toe_shape is round, not square" in note
    assert "toe_shape_source is auto, not manual" in note
    assert "43283_EM:" in note
    assert "sub_category is Ballerinas, not Loafers" in note
    assert "source manual" not in verified_notes(mismatched).get("49201_B", "")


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
    assert STYLE_GROUP_NOTE in page
    assert SIMILARITY_NOTE in page
    assert "high cosine is not a correction" in page
    assert "source manual" not in page
    assert 'data-model="49201_B"' in page
    assert "Save decisions" in page
    assert "pagehide" in page
    assert "keepalive: true" in page
    assert "change to square" in page
    for code in CHECK_MODELS:
        assert code in page


def test_decisions_keep_one_row_per_model_and_quote_comments(tmp_path):
    rows = normalize_decisions(
        [
            {"model": "52026_005", "model_id": 9, "current_toe": "square", "decision": "", "comment": ""},
            {"model": "51517_004", "current_toe": "round", "decision": "square", "comment": "soft, square"},
            {"model": "51517_004", "decision": "round", "comment": "duplicate"},
            {"model": "52199_002", "decision": "", "comment": "look again"},
        ]
    )
    assert [row["model"] for row in rows] == ["51517_004", "52199_002"]
    assert 'soft, square' in render_decisions_csv(rows)
    assert '"soft, square"' in render_decisions_csv(rows)
    written = write_decisions(tmp_path, rows)
    assert written["rows"] == 2
    assert "51517_004\tsquare\tround" in (tmp_path / "decisions.txt").read_text(encoding="utf-8")
