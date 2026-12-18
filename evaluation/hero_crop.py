"""Candidate product-region crop for the issue #3 isolation ablation.

Diagnostic only. Production still uses embeddings.isolate.propose_crops plus
catalog-score crop selection in match_image.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from embeddings.isolate import CropBox, pale_panels

HERO_GAP_FRAC = 0.18
PANEL_MAX_FRAC = 0.92
HERO_ASPECT = 1.15
DARK_LUMA = 48.0
DARK_STD = 18.0
MIN_CONTENT_FRAC = 0.20


def _luma(image: Image.Image) -> np.ndarray:
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    return 0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2]


def _chrome_band_limits(image: Image.Image) -> tuple[int, int]:
    """Drop solid dark status/nav bars; keep textured photo rows."""
    luma = _luma(image)
    height, width = luma.shape
    row_mean = luma.mean(axis=1)
    row_std = luma.std(axis=1)
    chrome = (row_mean < DARK_LUMA) & (row_std < DARK_STD)
    top = 0
    while top < height - 8 and bool(chrome[top]):
        top += 1
    bottom = height
    while bottom > top + 8 and bool(chrome[bottom - 1]):
        bottom -= 1
    if (bottom - top) / float(height) < MIN_CONTENT_FRAC:
        return 0, height
    return top, bottom


def _gap_hero(panels: list[CropBox], width: int, height: int) -> CropBox | None:
    ordered = sorted(panels, key=lambda box: (box.top, -box.area))
    for index in range(len(ordered) - 1):
        gap_top = ordered[index].bottom
        gap_bottom = ordered[index + 1].top
        if gap_bottom - gap_top < int(height * HERO_GAP_FRAC):
            continue
        left = min(ordered[index].left, ordered[index + 1].left)
        right = max(ordered[index].right, ordered[index + 1].right)
        return CropBox(left, gap_top, right, gap_bottom, "hero_gap")
    return None


def _upper_hero(panel: CropBox, height: int) -> CropBox:
    hero_h = min(panel.height, int(panel.width * HERO_ASPECT), int(height * 0.62))
    if hero_h >= int(panel.height * 0.85):
        return CropBox(panel.left, panel.top, panel.right, panel.bottom, "hero_panel")
    return CropBox(panel.left, panel.top, panel.right, panel.top + max(hero_h, 32), "hero_upper")


def candidate_hero_crop(image: Image.Image) -> CropBox:
    """Largest product-hero region: gap between chrome panels, else upper studio card, else chrome strip."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    full = CropBox(0, 0, width, height, "full")
    usable = [
        box
        for box in pale_panels(rgb)
        if box.area < int(width * height * PANEL_MAX_FRAC)
    ]
    gap = _gap_hero(usable, width, height)
    if gap is not None:
        return gap
    if usable:
        panel = max(usable, key=lambda box: (box.area, -box.top))
        return _upper_hero(panel, height)
    top, bottom = _chrome_band_limits(rgb)
    if top == 0 and bottom == height:
        return full
    return CropBox(0, top, width, bottom, "chrome_strip")
