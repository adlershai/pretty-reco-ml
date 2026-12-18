"""Issue #3 v3 ground-truth helpers. No SigLIP."""

from __future__ import annotations

from evaluation.retrieval_cases import normalize_model_key
from evaluation.v3_ground_truth import (
    build_labeled_examples,
    catalog_punctuation_collisions,
    classify_screenshot,
    unique_image_rows,
)


def test_dot_and_underscore_are_the_same_model() -> None:
    assert normalize_model_key("35663.PO") == normalize_model_key("35663_PO")
    collisions = catalog_punctuation_collisions(["35663.PO", "35663_PO", "40724.R", "40724_AV"])
    assert collisions["35663_PO"] == ["35663.PO", "35663_PO"]
    assert "40724_AV" not in collisions


def test_conflicting_and_confirmed_labels() -> None:
    examples = build_labeled_examples(
        [
            {"event_id": "1773", "s3_key": "ops/wati/t/1773.jpg", "matched_model": "x"},
            {"event_id": "969", "s3_key": "ops/wati/t/969.jpg", "matched_model": "53698_003"},
            {"event_id": "887", "s3_key": "wati/t/887.jpg", "matched_model": "53771_003"},
        ],
        [
            {
                "id": "1",
                "event_id": "1773",
                "verdict": "wrong",
                "correct_model": "69166_012",
                "created_at": "2026-10-08 11:00:00",
            },
            {
                "id": "2",
                "event_id": "1773",
                "verdict": "wrong",
                "correct_model": "49166_012",
                "created_at": "2026-10-09 15:00:00",
            },
            {
                "id": "3",
                "event_id": "969",
                "verdict": "correct",
                "correct_model": "",
                "predicted_model": "53698_003",
                "created_at": "2026-09-18 07:07:02",
            },
        ],
    )
    by_id = {item.event_id: item for item in examples}
    assert by_id[1773].metrics_eligible is False
    assert by_id[969].metrics_eligible is True
    assert by_id[969].expected_raw == "53698_003"
    assert by_id[887].expected_raw == "53771_003"
    assert by_id[887].source == "confirmed_set"


def test_unique_image_hash_and_screenshot_strata() -> None:
    unique, meta = unique_image_rows(
        [
            {"event_id": 1, "image_sha256": "aaa", "metrics_eligible": True, "expected_normalized": "A"},
            {"event_id": 2, "image_sha256": "aaa", "metrics_eligible": True, "expected_normalized": "A"},
            {"event_id": 3, "image_sha256": "bbb", "metrics_eligible": True, "expected_normalized": "B"},
        ]
    )
    assert [row["event_id"] for row in unique] == [1, 3]
    assert meta["unique_images"] == 2
    assert classify_screenshot(1041, tall=True, pale_panel=False, hero_reason="chrome_strip") == "social"
    assert classify_screenshot(1068, tall=True, pale_panel=True, hero_reason="hero_upper") == "website"
    assert classify_screenshot(1267, tall=False, pale_panel=True, hero_reason="full") == "photo"
