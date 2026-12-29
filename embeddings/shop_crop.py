"""Shop-screenshot packshot selection for watermark read and frozen-D fallback.

Validated layout is the 780x1688 mobile shop page. Other tall screenshots with
the same aspect ratio use the scaled boxes. Other inputs return no shop crop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from embeddings.isolate import CropBox, crop_image

SCREENSHOT_SIZE = (780, 1688)
HERO_BOX = (62, 200, 719, 856)
TILES = (
    ("tl", (75, 890, 376, 1190)),
    ("tr", (400, 890, 704, 1190)),
    ("bl", (75, 1238, 376, 1440)),
    ("br", (400, 1238, 704, 1440)),
)
HERO_CORNER = 80
TILE_CORNER = 40
LIFESTYLE_CORNER_STD = 4.0
TILE_PRESENT_FRAC = 0.2
SHOP_ASPECT = SCREENSHOT_SIZE[0] / SCREENSHOT_SIZE[1]
SHOP_ASPECT_TOL = 0.03
SHOP_HERO_MEAN = 200.0
SHOP_TILE_MEAN = 200.0
SHOP_PALE_TILES = 3
BRIGHT_ROW = 180.0
PINK_STEP = 5
PINK_ROW = 0.45
PINK_MIN_SIDE = 80
PINK_MIN_WIDTH_FRAC = 0.6
PINK_EDGE_FILL = 0.9
PINK_TOP_CORNER_STD = 3.0
PINK_MEAN = 180.0


@dataclass(frozen=True)
class ShopSelection:
    layout_ok: bool
    selected: str | None
    box: CropBox | None
    crop: Image.Image | None
    hero_lifestyle: bool | None
    no_suitable_tile: bool
    detail: dict[str, Any]


def luma_sat(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    luma = 0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2]
    sat = array.max(axis=2) - array.min(axis=2)
    return luma, sat


def corner_std(luma: np.ndarray, corner: int) -> float:
    height, width = luma.shape
    size = min(corner, height, width)
    patches = (
        luma[:size, :size],
        luma[:size, -size:],
        luma[-size:, :size],
        luma[-size:, -size:],
    )
    return float(np.concatenate([patch.ravel() for patch in patches]).std())


def tile_present(image: Image.Image) -> bool:
    luma, _sat = luma_sat(image)
    return float((luma < 254).mean()) >= TILE_PRESENT_FRAC


def is_lifestyle(image: Image.Image, corner: int) -> tuple[bool, float]:
    luma, _sat = luma_sat(image)
    std = corner_std(luma, corner)
    return std > LIFESTYLE_CORNER_STD, std


def _mean_luma(image: Image.Image) -> float:
    return float(np.asarray(image.convert("RGB"), dtype=np.float32).mean())


def shop_layout_applicable(image: Image.Image) -> bool:
    """True for a mobile shop product page, not a same-aspect WhatsApp screenshot."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    if width < 200 or height <= width:
        return False
    aspect = width / float(height)
    if abs(aspect - SHOP_ASPECT) > SHOP_ASPECT_TOL:
        return False
    hero = crop_image(rgb, _scale_box(HERO_BOX, rgb, "shop_hero"))
    if _mean_luma(hero) < SHOP_HERO_MEAN:
        return False
    pale_tiles = 0
    for name, box in TILES:
        tile = crop_image(rgb, _scale_box(box, rgb, f"shop_tile_{name}"))
        if _mean_luma(tile) >= SHOP_TILE_MEAN:
            pale_tiles += 1
    return pale_tiles >= SHOP_PALE_TILES


def _scale_box(box: tuple[int, int, int, int], image: Image.Image, reason: str) -> CropBox:
    width, height = image.size
    scale_x = width / float(SCREENSHOT_SIZE[0])
    scale_y = height / float(SCREENSHOT_SIZE[1])
    left, top, right, bottom = box
    return CropBox(
        max(0, int(round(left * scale_x))),
        max(0, int(round(top * scale_y))),
        min(width, int(round(right * scale_x))),
        min(height, int(round(bottom * scale_y))),
        reason,
    )


def select_shop_packshot(image: Image.Image) -> ShopSelection:
    rgb = image.convert("RGB")
    if not shop_layout_applicable(rgb):
        return ShopSelection(False, None, None, None, None, False, {"layout_ok": False})
    hero_box = _scale_box(HERO_BOX, rgb, "shop_hero")
    hero = crop_image(rgb, hero_box)
    hero_lifestyle, hero_std = is_lifestyle(hero, max(8, int(round(HERO_CORNER * rgb.size[1] / SCREENSHOT_SIZE[1]))))
    tiles: list[dict[str, Any]] = []
    selected = "hero"
    selected_box = hero_box
    no_suitable_tile = False
    if hero_lifestyle:
        selected = None
        selected_box = None
        tile_corner = max(8, int(round(TILE_CORNER * rgb.size[1] / SCREENSHOT_SIZE[1])))
        for name, box in TILES:
            tile_box = _scale_box(box, rgb, f"shop_tile_{name}")
            tile = crop_image(rgb, tile_box)
            present = tile_present(tile)
            lifestyle, std = is_lifestyle(tile, tile_corner) if present else (False, 0.0)
            tiles.append(
                {
                    "tile": name,
                    "box": tile_box.as_list(),
                    "present": present,
                    "lifestyle": lifestyle,
                    "corner_std": std,
                }
            )
            if selected is None and present and not lifestyle:
                selected = name
                selected_box = tile_box
        no_suitable_tile = selected is None
    crop = crop_image(rgb, selected_box) if selected_box is not None else None
    return ShopSelection(
        True,
        selected,
        selected_box,
        crop,
        hero_lifestyle,
        no_suitable_tile,
        {
            "layout_ok": True,
            "hero_lifestyle": hero_lifestyle,
            "hero_corner_std": hero_std,
            "selected": selected,
            "selected_box": selected_box.as_list() if selected_box is not None else None,
            "no_suitable_tile": no_suitable_tile,
            "tiles": tiles,
        },
    )


def bright_packshot_crop(image: Image.Image) -> Image.Image | None:
    """Crop a bright packshot band out of a tall phone screenshot."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    if height <= width * 1.2:
        return None
    arr = np.asarray(rgb)
    luma = arr.mean(axis=2)
    row = luma.mean(axis=1)
    bright = np.where(row > BRIGHT_ROW)[0]
    if bright.size == 0:
        return None
    top = int(bright[0])
    bottom = int(bright[-1]) + 1
    band = bottom - top
    if band < 80:
        return None
    side = min(width, band)
    left = (width - side) // 2
    return rgb.crop((left, top, left + side, top + side))


def _pink_mask(image: Image.Image) -> np.ndarray:
    array = np.asarray(image.convert("RGB"), dtype=np.int16)
    red, green, blue = array[:, :, 0], array[:, :, 1], array[:, :, 2]
    return (
        (red > 210)
        & (red < 248)
        & (green > 200)
        & (green < 242)
        & (blue > 200)
        & (blue < 242)
        & (np.abs(red - green) < 20)
        & (np.abs(green - blue) < 16)
        & (red >= green)
    )


def _top_corner_std(image: Image.Image, corner: int = 40) -> float:
    luma, _sat = luma_sat(image)
    height, width = luma.shape
    size = min(corner, height, width)
    patches = (luma[:size, :size], luma[:size, -size:])
    return float(np.concatenate([patch.ravel() for patch in patches]).std())


def _pink_square(mask: np.ndarray, row: np.ndarray, hit: int) -> CropBox | None:
    height, width = mask.shape
    top = hit
    while top > 0 and hit - top < PINK_STEP and row[top - 1] >= PINK_ROW:
        top -= 1
    edge = mask[min(height - 1, top + 2)]
    cols = np.where(edge)[0]
    if cols.size == 0:
        return None
    left, right = int(cols[0]), int(cols[-1]) + 1
    side = right - left
    if side < max(PINK_MIN_SIDE, int(width * PINK_MIN_WIDTH_FRAC)):
        return None
    if float(edge[left:right].mean()) < PINK_EDGE_FILL:
        return None
    bottom = top + side
    if bottom > height:
        return None
    inside = float(mask[bottom - 3, left:right].mean())
    if inside < PINK_ROW:
        return None
    if bottom + 3 < height and float(mask[bottom + 3, left:right].mean()) >= PINK_ROW:
        return None
    return CropBox(left, top, right, bottom, "pink_hero")


def pink_packshot_crop(image: Image.Image) -> tuple[Image.Image, CropBox] | None:
    """Find the packshot canvas on a tall screenshot by scanning down for pink rows."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    if height <= width * 1.2:
        return None
    mask = _pink_mask(rgb)
    row = mask.mean(axis=1)
    y = 0
    while y < height - PINK_MIN_SIDE:
        if row[y] < PINK_ROW:
            y += PINK_STEP
            continue
        box = _pink_square(mask, row, y)
        if box is not None:
            crop = crop_image(rgb, box)
            if _mean_luma(crop) >= PINK_MEAN and _top_corner_std(crop) <= PINK_TOP_CORNER_STD:
                return crop, box
            y = box.bottom + PINK_STEP
            continue
        while y < height and row[y] >= PINK_ROW:
            y += PINK_STEP
    return None


def watermark_target(image: Image.Image, shop: ShopSelection) -> tuple[Image.Image, str]:
    if shop.crop is not None:
        return shop.crop, f"shop_{shop.selected}"
    band = bright_packshot_crop(image)
    if band is not None:
        return band, "bright_packshot"
    return image.convert("RGB"), "full"
