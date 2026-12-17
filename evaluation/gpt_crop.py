"""GPT screenshot-region proposal for experiment v4. Diagnostic only."""

from __future__ import annotations

from typing import Any

from embeddings.isolate import CropBox

CROP_PROMPT = """You look at a customer screenshot that may include browser chrome, app UI,
WhatsApp buttons, thumbnail grids, or a story frame.

Find the single main product image of the shoe that should be used for catalog identity:
the hero packshot or the primary on-feet product photo. Do not choose tiny thumbnails,
icons, or UI chrome.

Return found_product_image=false if no usable shoe product region exists.
Coordinates are fractions of the original image: 0 is left/top, 1 is right/bottom.
"""

CROP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["found_product_image", "left", "top", "right", "bottom", "reason"],
    "properties": {
        "found_product_image": {"type": "boolean"},
        "left": {"type": "number"},
        "top": {"type": "number"},
        "right": {"type": "number"},
        "bottom": {"type": "number"},
        "reason": {"type": "string"},
    },
}


def parse_gpt_crop(payload: Any, width: int, height: int) -> CropBox | None:
    if not isinstance(payload, dict) or not payload.get("found_product_image"):
        return None
    try:
        left = float(payload.get("left"))
        top = float(payload.get("top"))
        right = float(payload.get("right"))
        bottom = float(payload.get("bottom"))
    except (TypeError, ValueError):
        return None
    vals = [left, top, right, bottom]
    if max(abs(value) for value in vals) <= 1.5:
        left *= width
        top *= height
        right *= width
        bottom *= height
    left_i = max(0, min(int(round(left)), width - 1))
    top_i = max(0, min(int(round(top)), height - 1))
    right_i = max(left_i + 1, min(int(round(right)), width))
    bottom_i = max(top_i + 1, min(int(round(bottom)), height))
    area = (right_i - left_i) * (bottom_i - top_i)
    frac = area / float(max(1, width * height))
    if frac < 0.05 or frac > 0.98:
        return None
    if right_i - left_i < 16 or bottom_i - top_i < 16:
        return None
    return CropBox(left_i, top_i, right_i, bottom_i, "gpt_crop")
