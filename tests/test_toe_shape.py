"""Toe-shape labels, skip rules, and manifest wiring. No database and no GPT."""

from __future__ import annotations

from embeddings.metric_catalog import build_manifest
from embeddings.toe_shape import (
    ToeShapeSettings,
    build_vision_request,
    canonical_toe_shape,
    classification_action,
    classify_views,
    estimate_cost_usd,
    image_fingerprint,
    packshot_urls,
    parse_classification,
    reachable_urls,
    representative_models,
    usage_from_response,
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


def test_missing_packshot_url_is_not_sent() -> None:
    class Response:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code

    urls = {
        "main": "https://media.example/main.jpg",
        "pers": "https://media.example/pers.jpg",
        "side": "https://media.example/side.jpg",
    }

    def head(url: str, timeout: int = 20, allow_redirects: bool = True) -> Response:
        return Response(404 if url.endswith("pers.jpg") else 200)

    kept = reachable_urls(urls, head)
    assert list(kept) == ["main", "side"]


def test_one_request_uses_every_available_view() -> None:
    urls = packshot_urls("42768.S", ["main", "side"])
    assert urls["main"].endswith("/42768_S.jpg")
    assert "pers" not in urls
    seen: dict[str, object] = {}

    def complete(request: dict) -> dict:
        seen["request"] = request
        return {"text": '{"toe_shape":"pointed","confident":true}'}

    settings = ToeShapeSettings("gpt-6.1-terra", "none", "high")
    assert classify_views("42768.S", urls, complete, settings=settings).label == "pointed"
    request = build_vision_request("42768.S", urls, settings=settings)
    assert request["model"] == "gpt-6.1-terra"
    assert request["reasoning"] == {"effort": "none"}
    images = [part for part in request["input"][0]["content"] if part["type"] == "input_image"]
    assert len(images) == 2
    assert all(part["detail"] == "high" for part in images)
    assert "gpt-4.1" not in request["model"]


def test_usage_cost_uses_terra_rates() -> None:
    body = {
        "model": "gpt-6.1-terra",
        "output": [{"content": [{"text": '{"toe_shape":"round","confident":true}'}]}],
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 20,
            "input_tokens_details": {"cached_tokens": 200},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }
    call = usage_from_response(body, requested_model="gpt-6.1-terra")
    assert call.label == "round"
    assert call.reasoning_tokens == 0
    assert call.estimated_cost_usd == estimate_cost_usd(
        model="gpt-6.1-terra",
        input_tokens=1000,
        output_tokens=20,
        cached_input_tokens=200,
    )
    assert estimate_cost_usd(model="other", input_tokens=1, output_tokens=1) is None


def test_representative_batch_spreads_categories() -> None:
    rows = []
    for index in range(1, 11):
        rows.append({"model_id": index, "category": "Ballerinas"})
    rows.append({"model_id": 100, "category": "Heels"})
    rows.append({"model_id": 101, "category": "Heels"})
    rows.append({"model_id": 200, "category": "Girls"})
    picked = representative_models(rows, limit=4)
    categories = [row["category"] for row in picked]
    assert categories.count("Heels") == 2
    assert categories.count("Ballerinas") == 2
    assert "Girls" not in categories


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
