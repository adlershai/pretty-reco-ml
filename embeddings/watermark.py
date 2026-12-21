"""Hidden packshot model code: stamp, reveal, and decode.

Stamp and decode must use the same bundled font. Consolas Bold was used in the
issue 32 probes; production Linux does not ship that font, so both sides use
JetBrains Mono Bold.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from data.config import LOCAL_ROOT

FONT_PATH = Path(__file__).resolve().parent / "fonts" / "JetBrainsMono-Bold.ttf"
FONT_SIZE = 60
DELTA = 2
PAD_X = 20
PAD_Y = 20
DECODE_SIZE = (1024, 1024)
APP_SIZE = (1000, 1024)
APP_ASPECT = APP_SIZE[0] / APP_SIZE[1]
APP_ASPECT_TOL = 0.02
DEFAULT_MIN_SCORE = 0.40
DEFAULT_MIN_GAP = 0.08
TEMPLATE_BACKGROUND = (233, 224, 225)
TEMPLATE_CACHE_PATH = LOCAL_ROOT / "cache" / "watermark_templates.npz"
logger = logging.getLogger("embeddings.watermark")


@dataclass(frozen=True)
class WatermarkRead:
    model: str
    score: float
    gap: float
    runner_up: str
    accepted: bool
    reason: str


def min_score() -> float:
    raw = os.environ.get("WATERMARK_MIN_SCORE", "").strip()
    if not raw:
        return DEFAULT_MIN_SCORE
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_MIN_SCORE
    return value if value > 0 else DEFAULT_MIN_SCORE


def min_gap() -> float:
    raw = os.environ.get("WATERMARK_MIN_GAP", "").strip()
    if not raw:
        return DEFAULT_MIN_GAP
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_MIN_GAP
    return value if value >= 0 else DEFAULT_MIN_GAP


def font_path() -> Path:
    override = os.environ.get("WATERMARK_FONT", "").strip()
    path = Path(override) if override else FONT_PATH
    if not path.is_file():
        raise FileNotFoundError(f"watermark font not found: {path}")
    return path


def text_mask(size: tuple[int, int], model: str) -> Image.Image:
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    font = ImageFont.truetype(str(font_path()), FONT_SIZE)
    draw.text((PAD_X, size[1] - PAD_Y - FONT_SIZE - 4), model, font=font, fill=255)
    return mask.filter(ImageFilter.MaxFilter(3))


def hide_code(image: Image.Image, model: str) -> Image.Image:
    canvas = image.convert("RGB")
    mask = text_mask(canvas.size, model)
    arr = np.asarray(canvas).astype(np.int16)
    marked = np.asarray(mask) > 40
    arr[marked] = np.clip(arr[marked] - DELTA, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def reveal(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    height, width = arr.shape[:2]
    corner = arr[int(height * 0.82) :, : int(width * 0.58)]
    background = np.median(corner.reshape(-1, 3), axis=0)
    heat = np.clip((background - corner).mean(axis=2) * 22.0, 0, 255).astype(np.uint8)
    revealed = Image.fromarray(heat, "L")
    return revealed.resize((revealed.width * 3, revealed.height * 3), Image.Resampling.NEAREST)


def text_band(revealed: np.ndarray) -> np.ndarray:
    height, width = revealed.shape
    return revealed[int(height * 0.42) :, : int(width * 0.70)]


def render_revealed_template(model: str, size: tuple[int, int] = DECODE_SIZE) -> np.ndarray:
    blank = Image.new("RGB", size, TEMPLATE_BACKGROUND)
    hidden = hide_code(blank, model)
    return np.asarray(reveal(hidden), dtype=np.float32)


def _correlation(observed: np.ndarray, expected: np.ndarray) -> float:
    obs = observed - observed.mean()
    exp = expected - expected.mean()
    denom = float(np.linalg.norm(obs) * np.linalg.norm(exp))
    if not denom:
        return -1.0
    return float((obs * exp).sum() / denom)


_TEMPLATE_CACHE: dict[str, np.ndarray] = {}
_CACHE_LOADED = False


def _render_template_uint8(model: str) -> np.ndarray:
    band = text_band(render_revealed_template(model, DECODE_SIZE))
    return np.clip(np.rint(band), 0, 255).astype(np.uint8)


def _load_template_cache() -> None:
    global _CACHE_LOADED
    if _CACHE_LOADED:
        return
    _CACHE_LOADED = True
    if not TEMPLATE_CACHE_PATH.is_file():
        return
    try:
        payload = np.load(TEMPLATE_CACHE_PATH, allow_pickle=True)
        models = [str(model) for model in payload["models"]]
        bands = np.asarray(payload["bands"], dtype=np.uint8)
        for model, band in zip(models, bands):
            _TEMPLATE_CACHE[model] = band
        logger.info("watermark templates loaded: %s", len(_TEMPLATE_CACHE))
    except (OSError, ValueError, KeyError, IndexError):
        logger.exception("watermark template cache unreadable")


def _save_template_cache() -> None:
    if not _TEMPLATE_CACHE:
        return
    models = list(_TEMPLATE_CACHE)
    bands = np.stack([_TEMPLATE_CACHE[model] for model in models])
    try:
        TEMPLATE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(TEMPLATE_CACHE_PATH, models=np.array(models), bands=bands)
    except OSError:
        logger.exception("watermark template cache write failed")


def warm_templates(candidates: list[str]) -> None:
    _load_template_cache()
    missing = [model for model in candidates if model not in _TEMPLATE_CACHE]
    if not missing:
        return
    for model in missing:
        _TEMPLATE_CACHE[model] = _render_template_uint8(model)
    _save_template_cache()
    logger.info("watermark templates ready: %s", len(_TEMPLATE_CACHE))


def template_band(model: str) -> np.ndarray:
    cached = _TEMPLATE_CACHE.get(model)
    if cached is None:
        cached = _render_template_uint8(model)
        _TEMPLATE_CACHE[model] = cached
    return cached.astype(np.float32)


def normalize_for_decode(image: Image.Image) -> Image.Image:
    """Restore the 1024 stamp frame. App crops are 1000x1024, so pad instead of stretch."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    if height > 0 and width < height and abs((width / float(height)) - APP_ASPECT) <= APP_ASPECT_TOL:
        canvas = Image.new("RGB", (height, height), rgb.getpixel((0, 0)))
        canvas.paste(rgb, ((height - width) // 2, 0))
        rgb = canvas
    return rgb.resize(DECODE_SIZE, Image.Resampling.LANCZOS)


def score_candidates(image: Image.Image, candidates: list[str]) -> list[tuple[str, float]]:
    normalized = normalize_for_decode(image)
    observed = text_band(np.asarray(reveal(normalized), dtype=np.float32))
    scored = [(model, _correlation(observed, template_band(model))) for model in candidates]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def already_stamped(image: Image.Image, model: str, *, threshold: float = 0.40) -> bool:
    normalized = normalize_for_decode(image)
    observed = text_band(np.asarray(reveal(normalized), dtype=np.float32))
    return _correlation(observed, template_band(model)) >= threshold


def decode_watermark(
    image: Image.Image,
    candidates: list[str],
    *,
    score_cut: float | None = None,
    gap_cut: float | None = None,
) -> WatermarkRead:
    codes = [str(code).strip() for code in candidates if str(code).strip()]
    if len(codes) < 2:
        return WatermarkRead("", -1.0, 0.0, "", False, "too_few_candidates")
    warm_templates(codes)
    scored = score_candidates(image, codes)
    winner, score = scored[0]
    runner_up, second = scored[1]
    gap = float(score - second)
    cut_score = DEFAULT_MIN_SCORE if score_cut is None else float(score_cut)
    cut_gap = DEFAULT_MIN_GAP if gap_cut is None else float(gap_cut)
    if score < cut_score:
        reason = "score_below_threshold"
        accepted = False
    elif gap <= cut_gap:
        reason = "gap_below_threshold"
        accepted = False
    else:
        reason = "thresholds_passed"
        accepted = True
    return WatermarkRead(winner, float(score), gap, runner_up, accepted, reason)
