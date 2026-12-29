"""Shop-page crop selection versus same-aspect WhatsApp screenshots."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from embeddings.shop_crop import (
    pink_packshot_crop,
    select_shop_packshot,
    shop_layout_applicable,
    watermark_target,
)

SHOP = Path("local/outputs/recognition_eval/dataset/screenshots/screenshot_2879.jpg")
LIFESTYLE = Path("local/outputs/recognition_eval/dataset/screenshots/screenshot_2953.jpg")
WHATSAPP = Path(
    "local/outputs/recognition_eval/issue32/watermark_test/s27_invisible/user_mobile_whatsapp/IMG_6394.png"
)


def _shop_page(*, lifestyle_hero: bool = False) -> Image.Image:
    image = Image.new("RGB", (780, 1688), (248, 244, 245))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 779, 110), fill=(20, 20, 22))
    if lifestyle_hero:
        draw.rectangle((62, 200, 718, 855), fill=(236, 230, 224))
        draw.rectangle((62, 200, 150, 290), fill=(40, 70, 90))
        draw.rectangle((630, 760, 718, 855), fill=(30, 30, 30))
        draw.rectangle((62, 760, 150, 855), fill=(180, 150, 70))
        draw.rectangle((630, 200, 718, 290), fill=(20, 40, 60))
    else:
        draw.rectangle((62, 200, 718, 855), fill=(244, 238, 239))
    for box in ((75, 890, 376, 1190), (400, 890, 704, 1190), (75, 1238, 376, 1440), (400, 1238, 704, 1440)):
        draw.rectangle(box, fill=(242, 236, 237))
    return image


def _whatsapp_shot() -> Image.Image:
    image = Image.new("RGB", (1170, 2532), (8, 8, 10))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 700, 1169, 1869), fill=(236, 228, 230))
    return image


def test_shop_product_hero_is_selected() -> None:
    image = _shop_page()
    assert shop_layout_applicable(image) is True
    shop = select_shop_packshot(image)
    assert shop.selected == "hero"
    assert shop.box is not None
    assert shop.box.as_list() == [62, 200, 719, 856]


def test_lifestyle_hero_uses_first_packshot_tile() -> None:
    image = _shop_page(lifestyle_hero=True)
    shop = select_shop_packshot(image)
    assert shop.layout_ok is True
    assert shop.hero_lifestyle is True
    assert shop.selected == "tl"


def _browser_shop_shot() -> Image.Image:
    image = Image.new("RGB", (945, 2048), (248, 248, 248))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 944, 360), fill=(20, 20, 22))
    draw.rectangle((75, 500, 869, 1294), fill=(233, 224, 225))
    draw.rectangle((75, 1340, 400, 1660), fill=(233, 224, 225))
    return image


def test_pink_detector_finds_hero_below_browser_chrome() -> None:
    image = _browser_shop_shot()
    found = pink_packshot_crop(image)
    assert found is not None
    crop, box = found
    assert box.as_list() == [75, 500, 870, 1295]
    assert crop.size == (795, 795)


def test_pink_detector_rejects_lifestyle_top_corners() -> None:
    image = Image.new("RGB", (945, 2048), (248, 248, 248))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 944, 360), fill=(20, 20, 22))
    draw.rectangle((75, 500, 869, 1294), fill=(233, 224, 225))
    draw.rectangle((75, 510, 180, 620), fill=(40, 70, 90))
    draw.rectangle((760, 510, 869, 620), fill=(30, 30, 30))
    assert pink_packshot_crop(image) is None


def test_pink_detector_finds_the_exact_top_edge() -> None:
    image = Image.new("RGB", (945, 2048), (248, 248, 248))
    ImageDraw.Draw(image).rectangle((75, 511, 869, 1305), fill=(233, 224, 225))
    found = pink_packshot_crop(image)
    assert found is not None
    assert found[1].as_list() == [75, 511, 870, 1306]


def test_pink_detector_ignores_a_tile_grid() -> None:
    image = Image.new("RGB", (780, 1688), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((75, 400, 376, 700), fill=(233, 224, 225))
    draw.rectangle((400, 400, 704, 700), fill=(233, 224, 225))
    assert pink_packshot_crop(image) is None


def test_whatsapp_screenshot_is_not_treated_as_a_shop_page() -> None:
    image = _whatsapp_shot()
    assert shop_layout_applicable(image) is False
    shop = select_shop_packshot(image)
    target, reason = watermark_target(image, shop)
    assert reason == "bright_packshot"
    assert target.size[0] == target.size[1]


@pytest.mark.skipif(not SHOP.is_file(), reason="local shop screenshot missing")
def test_real_shop_screenshot_selects_hero() -> None:
    image = Image.open(SHOP).convert("RGB")
    shop = select_shop_packshot(image)
    assert shop.selected == "hero"


@pytest.mark.skipif(not LIFESTYLE.is_file(), reason="local lifestyle screenshot missing")
def test_real_lifestyle_screenshot_selects_first_tile() -> None:
    image = Image.open(LIFESTYLE).convert("RGB")
    shop = select_shop_packshot(image)
    assert shop.selected == "tl"


@pytest.mark.skipif(not WHATSAPP.is_file(), reason="local WhatsApp screenshot missing")
def test_real_whatsapp_screenshot_uses_bright_packshot() -> None:
    image = Image.open(WHATSAPP).convert("RGB")
    assert shop_layout_applicable(image) is False
    shop = select_shop_packshot(image)
    _target, reason = watermark_target(image, shop)
    assert reason == "bright_packshot"
