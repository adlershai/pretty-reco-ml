"""Embed two independent copies of a model_id into a 1024x1024 packshot."""

from __future__ import annotations

import numpy as np
from PIL import Image

from watermark_v2.coding import encode
from watermark_v2.config import CANVAS, CYCLE1, V2Config
from watermark_v2.pattern import blur, data_length, luma, render


def adaptive_gain(region: np.ndarray, cfg: V2Config) -> np.ndarray:
    """Per-pixel amplitude from local brightness, saturation, texture, and headroom."""
    y = luma(region)
    mean = blur(y, 6)
    texture = blur(np.abs(y - mean), 6)
    chroma = region.max(axis=2) - region.min(axis=2)
    # Eyes notice small changes most in mid-to-light flat tones; dark and saturated areas hide more.
    tone = np.interp(mean, [0, 40, 100, 200, 255], [1.6, 1.4, 1.1, 1.0, 1.1]).astype(np.float32)
    tone = tone * (1.0 + 0.25 * np.clip(chroma / 120.0, 0, 1))
    gain = cfg.amplitude * tone + cfg.texture_gain * np.minimum(texture, 12.0)
    return np.minimum(gain, cfg.max_amplitude)


def _apply(region: np.ndarray, delta: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Add the same luminance offset to all channels, shifting the mean where a channel would clip."""
    low = region.min(axis=2)
    high = region.max(axis=2)
    room = np.minimum(gain, 0.5 * (255.0 - (high - low)))
    shift = np.clip(room - low, 0, None) - np.clip(high + room - 255.0, 0, None)
    shift = blur(shift.astype(np.float32), 4)
    return region + (delta + shift)[..., None]


def embed(image: Image.Image, model_id: int, cfg: V2Config = CYCLE1, *, second_id: int | None = None) -> Image.Image:
    rgb = image.convert("RGB")
    if rgb.size != (CANVAS, CANVAS):
        raise ValueError("V2 expects a 1024x1024 packshot")
    arr = np.asarray(rgb, dtype=np.float32).copy()
    ids = (model_id, model_id if second_id is None else second_id)
    for copy, (x, y) in enumerate(cfg.origins()):
        region = arr[y : y + cfg.side, x : x + cfg.side]
        tile = render(cfg, encode(ids[copy], data_length(cfg), copy), copy)
        gain = adaptive_gain(region, cfg)
        arr[y : y + cfg.side, x : x + cfg.side] = _apply(region, tile * gain, gain)
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), "RGB")
