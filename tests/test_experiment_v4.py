"""Issue #3 v4 crop parsing and screenshot-set helpers. No OpenAI."""

from __future__ import annotations

from evaluation.gpt_crop import parse_gpt_crop
from evaluation.v4_set import load_screenshot_rows, verifier_outcome


def test_fractional_crop_is_accepted() -> None:
    box = parse_gpt_crop(
        {"found_product_image": True, "left": 0.1, "top": 0.2, "right": 0.8, "bottom": 0.9},
        1000,
        2000,
    )
    assert box is not None
    assert box.reason == "gpt_crop"
    assert box.left == 100
    assert box.top == 400
    assert box.right == 800
    assert box.bottom == 1800


def test_tiny_or_full_frame_crop_abstains() -> None:
    assert parse_gpt_crop(
        {"found_product_image": True, "left": 0.49, "top": 0.49, "right": 0.51, "bottom": 0.51},
        1000,
        1000,
    ) is None
    assert parse_gpt_crop(
        {"found_product_image": True, "left": 0, "top": 0, "right": 1, "bottom": 1},
        1000,
        1000,
    ) is None
    assert parse_gpt_crop({"found_product_image": False, "left": 0, "top": 0, "right": 1, "bottom": 1}, 100, 100) is None
    assert parse_gpt_crop(None, 100, 100) is None


def test_pixel_crop_is_accepted() -> None:
    box = parse_gpt_crop(
        {"found_product_image": True, "left": 40, "top": 80, "right": 400, "bottom": 500},
        640,
        640,
    )
    assert box is not None
    assert box.left == 40
    assert box.bottom == 500


def test_load_screenshot_rows_dedupes_and_drops_photos(tmp_path) -> None:
    csv_path = tmp_path / "per_image.csv"
    csv_path.write_text(
        "event_id,image_sha256,stratum,metrics_eligible,expected_raw\n"
        "721,aaa,website,True,54101_003\n"
        "727,aaa,website,True,54101_003\n"
        "861,bbb,photo,True,53698_003\n"
        "1041,ccc,social,True,51604_035\n"
        "1733,ddd,website,False,\n",
        encoding="utf-8",
    )
    rows = load_screenshot_rows(csv_path)
    assert [row["event_id"] for row in rows] == ["721", "1041"]


def test_verifier_outcome_normalizes_punctuation() -> None:
    assert (
        verifier_outcome({"status": "match", "match": {"model": "35663.PO"}}, "35663_PO")
        == "correct"
    )
    assert verifier_outcome({"status": "match", "match": {"model": "51604_A"}}, "54101_003") == "false_accept"
    assert verifier_outcome({"status": "uncertain", "match": None}, "51604_A") == "abstain"
