"""Issue 31 query freeze: confirmed labels, latest review, and original-19 overlap."""

from __future__ import annotations

from evaluation.issue31_acceptance import confirmed_wati_labels, training_pool_ids
from evaluation.wati_labels import CONFIRMED


def test_latest_review_resolves_an_earlier_sku_conflict() -> None:
    matches = [{"event_id": 1773, "s3_key": "ops/wati/t/1773.jpg", "status": "matched", "matched_model": "52048_A", "image_kind": "shoe"}]
    reviews = [
        {
            "id": 23,
            "event_id": 1773,
            "s3_key": "ops/wati/t/1773.jpg",
            "predicted_model": "52048_A",
            "verdict": "wrong",
            "correct_model": "69166_012",
            "created_at": "2026-10-08T08:45:39.000Z",
        },
        {
            "id": 31,
            "event_id": 1773,
            "s3_key": "ops/wati/t/1773.jpg",
            "predicted_model": "52048_A",
            "verdict": "wrong",
            "correct_model": "49166_012",
            "created_at": "2026-10-09T12:10:19.000Z",
        },
    ]
    accepted, dropped = confirmed_wati_labels(matches, reviews, confirmed={})
    assert accepted[1773]["model"] == "49166_012"
    assert accepted[1773]["earlier_label_conflict"] is True
    assert dropped == []


def test_original_confirmed_set_is_kept_and_order_images_drop() -> None:
    matches = [
        {"event_id": 887, "s3_key": "ops/wati/t/887.jpg", "status": "matched", "matched_model": "53771_003", "image_kind": ""},
        {"event_id": 753, "s3_key": "ops/wati/t/753.jpg", "status": "order", "matched_model": "53698_003", "image_kind": "order"},
        {"event_id": 2000, "s3_key": "ops/wati/t/2000.jpg", "status": "matched", "matched_model": "51604_A", "image_kind": "shoe"},
    ]
    reviews = [
        {
            "id": 1,
            "event_id": 2000,
            "s3_key": "ops/wati/t/2000.jpg",
            "predicted_model": "51604_A",
            "verdict": "correct",
            "correct_model": "",
            "created_at": "2026-11-01T00:00:00.000Z",
        },
        {
            "id": 2,
            "event_id": 753,
            "s3_key": "ops/wati/t/753.jpg",
            "predicted_model": "53698_003",
            "verdict": "correct",
            "correct_model": "",
            "created_at": "2026-11-01T00:00:00.000Z",
        },
    ]
    accepted, dropped = confirmed_wati_labels(matches, reviews, confirmed={887: "53771_003"})
    assert accepted[887]["original_historical"] is True
    assert accepted[2000]["model"] == "51604_A"
    assert 753 not in accepted
    assert any(row["event_id"] == 753 and row["reason"] == "order" for row in dropped)


def test_review_cannot_override_the_original_confirmed_label() -> None:
    matches = [{"event_id": 845, "s3_key": "ops/wati/t/845.jpg", "status": "matched", "matched_model": "52792_006", "image_kind": "shoe"}]
    reviews = [
        {
            "id": 9,
            "event_id": 845,
            "s3_key": "ops/wati/t/845.jpg",
            "predicted_model": "52792_006",
            "verdict": "wrong",
            "correct_model": "11111_A",
            "created_at": "2026-11-01T00:00:00.000Z",
        }
    ]
    accepted, dropped = confirmed_wati_labels(matches, reviews, confirmed={845: "52792_006"})
    assert 845 not in accepted
    assert dropped[0]["reason"] == "confirmed_review_conflict"


def test_training_pool_excludes_reserved_and_unlabeled_models() -> None:
    manifest = [
        {"model_id": 1, "split": "train", "category": "Ballerinas", "toe_shape": "round", "views": ["main"]},
        {"model_id": 2, "split": "train", "category": "Ballerinas", "toe_shape": "round", "views": ["main"]},
        {"model_id": 3, "split": "held_out", "category": "Boots", "toe_shape": "square", "views": ["main"]},
        {"model_id": 4, "split": "train", "category": "Girls", "toe_shape": "round", "views": ["main"]},
        {"model_id": 5, "split": "train", "category": "Shoes", "toe_shape": "", "views": ["main"]},
    ]
    assert training_pool_ids(manifest, {2}) == {1}
    assert 887 in CONFIRMED
