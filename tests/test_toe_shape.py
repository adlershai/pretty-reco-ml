"""Toe-shape labels, skip rules, and manifest wiring. No database and no GPT."""

from __future__ import annotations

from embeddings.metric_catalog import build_manifest
from embeddings.toe_shape import (
    build_vision_request,
    canonical_toe_shape,
    classification_action,
    classify_views,
    image_fingerprint,
    packshot_urls,
    parse_classification,
)


def test_only_three_labels_are_accepted() -> None:
    assert canonical_toe_shape(" Round ") == "round"
    assert canonical_toe_shape("square") == "square"
    assert canonical_toe_shape("pointed") == "pointed"
    assert canonical_toe_shape(None) is None
    assert canonical_toe_shape("") is None
    assert canonical_toe_shape("uncertain") is None
    assert canonical_toe_shape("almond") is None


def test_uncertain_answer_stays_null() -> None:
    assert parse_classification({"toe_shape": "round", "confident": False}) is None
    assert parse_classification({"toe_shape": None, "confident": True}) is None
    assert parse_classification({"toe_shape": "square", "confident": True}) == "square"
    assert parse_classification("not-json") is None


def test_manual_and_unchanged_labels_are_skipped() -> None:
    fingerprint = image_fingerprint([("side", "b"), ("main", "a")])
    assert fingerprint == image_fingerprint([("main", "a"), ("side", "b")])
    assert classification_action(
        stored_source="manual",
        stored_hash=fingerprint,
        fingerprint=fingerprint,
    ) == "skip_manual"
    assert classification_action(
        stored_source="manual",
        stored_hash="old",
        fingerprint=fingerprint,
        override_manual=True,
    ) == "classify"
    assert classification_action(
        stored_source="auto",
        stored_hash=fingerprint,
        fingerprint=fingerprint,
    ) == "skip_unchanged"
    assert classification_action(
        stored_source="auto",
        stored_hash=fingerprint,
        fingerprint=fingerprint,
        reclassify=True,
    ) == "classify"
    assert classification_action(
        stored_source="auto",
        stored_hash="old",
        fingerprint=fingerprint,
    ) == "classify"


def test_one_request_uses_every_available_view() -> None:
    urls = packshot_urls("42768.S", ["main", "side"])
    assert urls["main"].endswith("/42768_S.jpg")
    assert "pers" not in urls
    seen: dict[str, object] = {}

    def complete(request: dict) -> dict:
        seen["request"] = request
        return {"text": '{"toe_shape":"pointed","confident":true}'}

    assert classify_views("42768.S", urls, complete) == "pointed"
    request = build_vision_request("42768.S", urls)
    images = [part for part in request["input"][0]["content"] if part["type"] == "input_image"]
    assert len(images) == 2


def test_null_toe_shape_still_trains_category() -> None:
    models = [
        {"id": 1, "model": "A", "sub_category": "Ballerinas", "toe_shape": None},
        {"id": 2, "model": "B", "sub_category": "Ballerinas", "toe_shape": "round"},
        {"id": 3, "model": "C", "sub_category": "Ballerinas", "toe_shape": "almond"},
    ]
    keys = [(1, "main"), (2, "main"), (3, "main")]
    manifest = build_manifest(
        models,
        keys,
        holdout_fraction=0.0,
        toe_shape_status="present",
    )
    by_id = {row["model_id"]: row for row in manifest}
    assert by_id[1]["split"] == "train"
    assert by_id[1]["toe_shape"] is None
    assert by_id[2]["toe_shape"] == "round"
    assert by_id[3]["toe_shape"] is None
    assert by_id[3]["split"] == "train"
