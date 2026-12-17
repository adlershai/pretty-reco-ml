"""Issue #3 experiment v2 helpers. No SigLIP."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from evaluation.box_label import extract_sku_tokens, resolve_catalog_sku
from evaluation.hero_crop import candidate_hero_crop
from evaluation.retrieval_cases import join_review_cases


def test_conflicting_label_excluded_from_metrics() -> None:
    cases = join_review_cases(
        [{"event_id": "1773", "s3_key": "ops/wati/t/1773.jpg"}],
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
        ],
    )
    case = cases[0]
    assert case.conflicting_history is True
    assert case.is_confirmed_failed is True
    assert case.metrics_eligible is False


def test_box_tokens_map_size_suffix_unambiguously() -> None:
    text = "47526.A Clementine 47526.A410 41 999.00"
    tokens = extract_sku_tokens(text)
    assert "47526.A" in tokens
    resolved = resolve_catalog_sku(tokens, ["47526.A", "49166_012", "35663.PO", "35663_PO"])
    assert resolved["status"] == "match"
    assert resolved["sku"] == "47526.A"


def test_box_normalized_twins_abstain_when_both_tokens_present() -> None:
    resolved = resolve_catalog_sku(["35663.PO", "35663_PO"], ["35663.PO", "35663_PO"])
    assert resolved["status"] == "abstain_ambiguous"
    exact = resolve_catalog_sku(["35663.PO"], ["35663.PO", "35663_PO"])
    assert exact["status"] == "match"
    assert exact["sku"] == "35663.PO"


def test_hero_crop_uses_gap_between_pale_chrome_bands() -> None:
    image = Image.new("RGB", (200, 500), (40, 30, 28))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 199, 90), fill=(236, 228, 230))
    draw.rectangle((0, 330, 199, 499), fill=(236, 228, 230))
    box = candidate_hero_crop(image)
    assert box.reason == "hero_gap"
    assert box.top >= 80
    assert box.bottom <= 340
    assert box.bottom - box.top > 150


def test_hero_crop_takes_upper_studio_card() -> None:
    image = Image.new("RGB", (200, 500), (20, 20, 22))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 80, 199, 489), fill=(236, 228, 230))
    box = candidate_hero_crop(image)
    assert box.reason in {"hero_upper", "hero_panel"}
    assert box.top >= 70
    assert box.bottom < 450 or box.reason == "hero_panel"


def test_hero_crop_strips_solid_dark_chrome() -> None:
    array = np.full((500, 200, 3), 90, dtype=np.uint8)
    array[:36] = 18
    array[470:] = 18
    rng = np.random.default_rng(0)
    array[36:470] = rng.integers(70, 160, size=(434, 200, 3), dtype=np.uint8)
    image = Image.fromarray(array, mode="RGB")
    box = candidate_hero_crop(image)
    assert box.reason == "chrome_strip"
    assert box.top >= 20
    assert box.bottom <= 480
