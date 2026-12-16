"""Toe-shape labels, skip rules, and manifest wiring. No database and no GPT."""

from __future__ import annotations

from embeddings.metric_catalog import build_manifest
import hashlib

import pytest

from data.db_client import DbApiResponseError
from data.prepare_metric_catalog import load_catalog_models
from embeddings.toe_shape import (
    ImageFetchError,
    ImageUnavailable,
    InvalidClassification,
    ToeShapeSettings,
    build_vision_request,
    canonical_toe_shape,
    classification_action,
    classify_views,
    decide_classification,
    estimate_cost_usd,
    fetch_view_hashes,
    image_fingerprint,
    packshot_urls,
    parse_classification,
    reachable_urls,
    representative_models,
    resolve_catalog_views,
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
    assert parse_classification({"toe_shape": None, "confident": False}) is None
    assert parse_classification({"toe_shape": "square", "confident": True}) == "square"


def test_invalid_response_is_not_a_stored_null() -> None:
    with pytest.raises(InvalidClassification):
        parse_classification("not-json")
    with pytest.raises(InvalidClassification):
        parse_classification({"toe_shape": "round"})
    with pytest.raises(InvalidClassification):
        parse_classification({"toe_shape": None, "confident": True})
    with pytest.raises(InvalidClassification):
        usage_from_response(
            {"status": "incomplete", "output": [{"type": "refusal"}]},
            requested_model="gpt-6.1-terra",
        )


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


def test_legacy_fingerprint_keeps_the_label_until_a_new_view_is_reachable() -> None:
    embedded = [("main", "a" * 64), ("pers", "b" * 64), ("side", "c" * 64)]
    sent = [("main", "a" * 64), ("side", "c" * 64)]
    legacy = image_fingerprint(embedded)
    action, content = decide_classification(
        stored_source="auto",
        stored_hash=legacy,
        sent=sent,
        embedded=embedded,
    )
    assert action == "skip_unchanged"
    assert content == image_fingerprint(sent)
    assert content != legacy
    arrived, _fingerprint = decide_classification(
        stored_source="auto",
        stored_hash=content,
        sent=embedded,
        embedded=embedded,
    )
    assert arrived == "classify"


def test_changed_catalog_bytes_are_classified_again() -> None:
    embedded = [("main", "a" * 64)]
    action, _fingerprint = decide_classification(
        stored_source="auto",
        stored_hash=image_fingerprint(embedded),
        sent=[("main", "d" * 64)],
        embedded=embedded,
    )
    assert action == "classify"


def test_transient_download_does_not_change_a_stored_label() -> None:
    stored = image_fingerprint([("main", "a" * 64), ("side", "c" * 64)])
    action, fingerprint = decide_classification(
        stored_source="auto",
        stored_hash=stored,
        sent=[("main", "a" * 64)],
        embedded=[("main", "a" * 64), ("side", "c" * 64)],
        transient=True,
    )
    assert action == "retry"
    assert fingerprint == ""


def test_dotted_catalog_file_is_used_before_the_underscore_alias() -> None:
    def fetch(url: str) -> bytes:
        name = url.rsplit("/", 1)[-1]
        if name.startswith("35663."):
            if name.endswith("_side.jpg"):
                return b"side"
            if name.endswith(".jpg"):
                return b"main"
        raise ImageUnavailable("404")

    resolved = resolve_catalog_views("35663.AJU", fetch)
    assert resolved.urls["main"].endswith("/35663.AJU.jpg")
    assert resolved.urls["side"].endswith("/35663.AJU_side.jpg")
    assert resolved.transient == ()
    assert "35663_AJU.jpg" not in " ".join(resolved.urls.values())


def test_one_model_can_mix_dotted_and_underscore_views() -> None:
    def fetch(url: str) -> bytes:
        name = url.rsplit("/", 1)[-1]
        if name == "35663.AJU.jpg":
            return b"main"
        if name == "35663_AJU_side.jpg":
            return b"side"
        raise ImageUnavailable("404")

    resolved = resolve_catalog_views("35663.AJU", fetch)
    assert resolved.urls["main"].endswith("/35663.AJU.jpg")
    assert resolved.urls["side"].endswith("/35663_AJU_side.jpg")
    assert resolved.missing == ("pers",)
    assert resolved.transient == ()


def test_underscore_alias_is_used_when_the_dotted_file_is_missing() -> None:
    def fetch(url: str) -> bytes:
        name = url.rsplit("/", 1)[-1]
        if name.startswith("35663."):
            raise ImageUnavailable("404")
        if name == "35663_AJU.jpg":
            return b"main"
        if name == "35663_AJU_side.jpg":
            return b"side"
        raise ImageUnavailable("404")

    resolved = resolve_catalog_views("35663.AJU", fetch)
    assert resolved.urls["main"].endswith("/35663_AJU.jpg")
    assert resolved.missing == ("pers",)


def test_transient_download_is_not_a_missing_image() -> None:
    def fetch(url: str) -> bytes:
        raise ImageFetchError("timed out")

    resolved = resolve_catalog_views("49558_B", fetch)
    assert resolved.hashes == {}
    assert resolved.missing == ()
    assert len(resolved.transient) == 3
    with pytest.raises(ImageFetchError):
        fetch_view_hashes({"main": "https://example/main.jpg"}, fetch)


def test_fingerprint_uses_downloaded_views_only() -> None:
    def fetch(url: str) -> bytes:
        if url.endswith("_pers.jpg"):
            raise FileNotFoundError("IMAGE_NOT_FOUND")
        if url.endswith("_side.jpg"):
            return b"side"
        return b"main"

    hashes = fetch_view_hashes(packshot_urls("49558_B", ["main", "pers", "side"]), fetch)
    assert set(hashes) == {"main", "side"}
    assert hashes["main"] == hashlib.sha256(b"main").hexdigest()


def test_missing_column_error_envelope_falls_back() -> None:
    class Client:
        def select(self, table: str, fields: list[str], order_by: str) -> list[dict[str, object]]:
            if "toe_shape" in fields:
                raise DbApiResponseError("Unknown column 'toe_shape' in 'field list'")
            return [{"id": 1, "model": "A", "sub_category": "Ballerinas"}]

    rows, status = load_catalog_models(Client())  # type: ignore[arg-type]
    assert status == "column_absent"
    assert rows[0]["model"] == "A"

    class Other:
        def select(self, table: str, fields: list[str], order_by: str) -> list[dict[str, object]]:
            raise DbApiResponseError("connection reset")

    with pytest.raises(DbApiResponseError, match="connection reset"):
        load_catalog_models(Other())  # type: ignore[arg-type]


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
