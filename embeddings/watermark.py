"""Hidden packshot model code: stamp, reveal, and decode.

Stamp and decode must use the same bundled font. Consolas Bold was used in the
issue 32 probes; production Linux does not ship that font, so both sides use
JetBrains Mono Bold.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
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
DEFAULT_MIN_GAP = 0.003
DEFAULT_MIN_CHAR_GAP = 0.02
TEMPLATE_CACHE_PATH = LOCAL_ROOT / "cache" / "watermark_templates_v2.npz"
REVEAL_GAIN = 22.0
# Pixels this much darker than the canvas are overlays or shoe, not stamp ink.
OVERLAY_DELTA = 12.0
CORNER_TOP = int(DECODE_SIZE[1] * 0.82)
CORNER_RIGHT = int(DECODE_SIZE[0] * 0.58)
BAND_TOP = 78
BAND_HEIGHT = DECODE_SIZE[1] - CORNER_TOP - BAND_TOP
BAND_WIDTH = 415
ALIGN_RANGE = 8
ALIGN_MIN_SCORE = 0.25
ALIGN_CANDIDATES = 8
CHAR_CHECK_RANGE = 0.08
CHAR_CHECK_LIMIT = 24
GLYPH_TOP = 36
GLYPH_BOTTOM = 96
SCORE_CHUNK = 128
logger = logging.getLogger("embeddings.watermark")


@dataclass(frozen=True)
class WatermarkRead:
    model: str
    score: float
    gap: float
    runner_up: str
    accepted: bool
    reason: str
    char_gap: float | None = None


def _env_float(name: str, default: float, *, allow_zero: bool) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if value > 0 or (allow_zero and value == 0):
        return value
    return default


def min_score() -> float:
    return _env_float("WATERMARK_MIN_SCORE", DEFAULT_MIN_SCORE, allow_zero=False)


def min_gap() -> float:
    return _env_float("WATERMARK_MIN_GAP", DEFAULT_MIN_GAP, allow_zero=True)


def min_char_gap() -> float:
    return _env_float("WATERMARK_MIN_CHAR_GAP", DEFAULT_MIN_CHAR_GAP, allow_zero=True)


def font_path() -> Path:
    override = os.environ.get("WATERMARK_FONT", "").strip()
    path = Path(override) if override else FONT_PATH
    if not path.is_file():
        raise FileNotFoundError(f"watermark font not found: {path}")
    return path


def stamp_text(model: str) -> str:
    """Catalog codes may use a dot; packshot filenames and stamps use an underscore."""
    return model.replace(".", "_")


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


def _corner_heat(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    height, width = arr.shape[:2]
    corner = arr[int(height * 0.82) :, : int(width * 0.58)]
    background = np.median(corner.reshape(-1, 3), axis=0)
    delta = (background - corner).mean(axis=2)
    delta = np.where(delta > OVERLAY_DELTA, 0.0, delta)
    return np.clip(delta * REVEAL_GAIN, 0, 255).astype(np.uint8)


def reveal(image: Image.Image) -> Image.Image:
    revealed = Image.fromarray(_corner_heat(image), "L")
    return revealed.resize((revealed.width * 3, revealed.height * 3), Image.Resampling.NEAREST)


def text_band(heat: np.ndarray, dy: int = 0, dx: int = 0) -> np.ndarray:
    top = BAND_TOP + dy
    left = dx
    band = np.zeros((BAND_HEIGHT, BAND_WIDTH), dtype=np.float32)
    y0, y1 = max(0, top), min(heat.shape[0], top + BAND_HEIGHT)
    x0, x1 = max(0, left), min(heat.shape[1], left + BAND_WIDTH)
    if y1 > y0 and x1 > x0:
        band[y0 - top : y1 - top, x0 - left : x1 - left] = heat[y0:y1, x0:x1]
    return band


def _correlation(observed: np.ndarray, expected: np.ndarray) -> float:
    obs = observed - observed.mean()
    exp = expected - expected.mean()
    denom = float(np.linalg.norm(obs) * np.linalg.norm(exp))
    if not denom:
        return -1.0
    return float((obs * exp).sum() / denom)


_TEMPLATE_CACHE: dict[str, np.ndarray] = {}
_CACHE_LOADED = False


@lru_cache(maxsize=2)
def _font(path: str) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, FONT_SIZE)


def _render_template(text: str) -> np.ndarray:
    """Render only the text band of the stamp mask, matching text_mask on a 1024 frame."""
    mask = Image.new("L", (BAND_WIDTH + 2, BAND_HEIGHT + 2), 0)
    origin_y = DECODE_SIZE[1] - PAD_Y - FONT_SIZE - 4 - (CORNER_TOP + BAND_TOP)
    ImageDraw.Draw(mask).text((PAD_X + 1, origin_y + 1), text, font=_font(str(font_path())), fill=255)
    ink = np.asarray(mask) > 40
    wide = ink[:, :-2] | ink[:, 1:-1] | ink[:, 2:]
    return (wide[:-2] | wide[1:-1] | wide[2:]).astype(np.uint8)


def _load_template_cache() -> None:
    global _CACHE_LOADED
    if _CACHE_LOADED:
        return
    _CACHE_LOADED = True
    if not TEMPLATE_CACHE_PATH.is_file():
        return
    try:
        payload = np.load(TEMPLATE_CACHE_PATH, allow_pickle=False)
        models = [str(model) for model in payload["models"]]
        bands = np.asarray(payload["bands"], dtype=np.uint8)
        if bands.shape[1:] != (BAND_HEIGHT, BAND_WIDTH):
            return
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
    missing = [text for text in dict.fromkeys(stamp_text(code) for code in candidates) if text not in _TEMPLATE_CACHE]
    if not missing:
        return
    for text in missing:
        _TEMPLATE_CACHE[text] = _render_template(text)
    _save_template_cache()
    logger.info("watermark templates ready: %s", len(_TEMPLATE_CACHE))


def _template(model: str) -> np.ndarray:
    text = stamp_text(model)
    cached = _TEMPLATE_CACHE.get(text)
    if cached is None:
        cached = _render_template(text)
        _TEMPLATE_CACHE[text] = cached
    return cached


def template_band(model: str) -> np.ndarray:
    return _template(model).astype(np.float32)


def normalize_for_decode(image: Image.Image) -> Image.Image:
    """Restore the 1024 stamp frame. App crops are 1000x1024, so pad instead of stretch."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    if height > 0 and width < height and abs((width / float(height)) - APP_ASPECT) <= APP_ASPECT_TOL:
        canvas = Image.new("RGB", (height, height), rgb.getpixel((0, 0)))
        canvas.paste(rgb, ((height - width) // 2, 0))
        rgb = canvas
    return rgb.resize(DECODE_SIZE, Image.Resampling.LANCZOS)


def _scores(observed: np.ndarray, models: list[str]) -> np.ndarray:
    obs = observed.ravel() - observed.mean()
    norm = float(np.linalg.norm(obs))
    if not norm:
        return np.full(len(models), -1.0, dtype=np.float32)
    obs = obs / norm
    total = obs.size
    out = np.empty(len(models), dtype=np.float32)
    for start in range(0, len(models), SCORE_CHUNK):
        chunk = np.stack([_template(model).ravel() for model in models[start : start + SCORE_CHUNK]])
        ink = chunk.sum(axis=1, dtype=np.float32)
        denom = np.sqrt(ink * (1.0 - ink / total))
        dots = chunk.astype(np.float32) @ obs
        out[start : start + len(chunk)] = np.where(denom > 0, dots / np.maximum(denom, 1e-6), -1.0)
    return out


def _observed_heat(image: Image.Image) -> np.ndarray:
    return _corner_heat(normalize_for_decode(image))


def score_candidates(image: Image.Image, candidates: list[str]) -> list[tuple[str, float]]:
    observed = text_band(_observed_heat(image))
    scores = _scores(observed, candidates)
    scored = [(model, float(score)) for model, score in zip(candidates, scores)]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def already_stamped(image: Image.Image, model: str, *, threshold: float = 0.40) -> bool:
    observed = text_band(_observed_heat(image))
    return float(_scores(observed, [model])[0]) >= threshold


def _align(heat: np.ndarray, models: list[str], scores: np.ndarray) -> np.ndarray:
    """Shift the read window a few pixels to absorb small crop errors."""
    best = (float(scores.max()), 0, 0)
    if best[0] < ALIGN_MIN_SCORE:
        return text_band(heat)
    top = [models[index] for index in np.argsort(-scores)[:ALIGN_CANDIDATES]]

    def probe(dy: int, dx: int) -> None:
        nonlocal best
        value = float(_scores(text_band(heat, dy, dx), top).max())
        if value > best[0]:
            best = (value, dy, dx)

    steps = range(-ALIGN_RANGE, ALIGN_RANGE + 1, 2)
    for dy in steps:
        for dx in steps:
            probe(dy, dx)
    _, cy, cx = best
    for dy in range(cy - 1, cy + 2):
        for dx in range(cx - 1, cx + 2):
            probe(dy, dx)
    return text_band(heat, best[1], best[2])


def _glyph_width() -> int:
    return int(round(_font(str(font_path())).getlength("0")))


def _char_margin(observed: np.ndarray, winner: str, rival: str, advance: int) -> float:
    """How much better the winner's glyphs fit than the rival's, on differing characters only."""
    length = max(len(winner), len(rival))
    cells = [index for index in range(length) if winner[index : index + 1] != rival[index : index + 1]]
    columns = [
        slice(PAD_X + advance * index, min(BAND_WIDTH, PAD_X + advance * (index + 1)))
        for index in cells
        if PAD_X + advance * index < BAND_WIDTH
    ]
    if not columns:
        return 0.0
    rows = slice(GLYPH_TOP, GLYPH_BOTTOM)
    seen = np.concatenate([observed[rows, col].ravel() for col in columns])
    winner_band = _template(winner)
    rival_band = _template(rival)
    good = np.concatenate([winner_band[rows, col].ravel() for col in columns]).astype(np.float32)
    other = np.concatenate([rival_band[rows, col].ravel() for col in columns]).astype(np.float32)
    return _correlation(seen, good) - _correlation(seen, other)


def decode_watermark(
    image: Image.Image,
    candidates: list[str],
    *,
    score_cut: float | None = None,
    gap_cut: float | None = None,
    char_cut: float | None = None,
) -> WatermarkRead:
    by_text: dict[str, str] = {}
    for code in candidates:
        model = str(code).strip()
        if model:
            by_text.setdefault(stamp_text(model), model)
    texts = list(by_text)
    if len(texts) < 2:
        return WatermarkRead("", -1.0, 0.0, "", False, "too_few_candidates")
    warm_templates(texts)
    heat = _observed_heat(image)
    scores = _scores(text_band(heat), texts)
    observed = _align(heat, texts, scores)
    if float(scores.max()) >= ALIGN_MIN_SCORE:
        scores = _scores(observed, texts)
    order = np.argsort(-scores, kind="stable")
    winner = texts[int(order[0])]
    runner_up = texts[int(order[1])]
    score = float(scores[order[0]])
    gap = score - float(scores[order[1]])
    cut_score = DEFAULT_MIN_SCORE if score_cut is None else float(score_cut)
    cut_gap = DEFAULT_MIN_GAP if gap_cut is None else float(gap_cut)
    cut_char = DEFAULT_MIN_CHAR_GAP if char_cut is None else float(char_cut)
    model = by_text[winner]
    rival = by_text[runner_up]
    if score < cut_score:
        return WatermarkRead(model, score, gap, rival, False, "score_below_threshold")
    if gap <= cut_gap:
        return WatermarkRead(model, score, gap, rival, False, "gap_below_threshold")

    advance = _glyph_width()
    char_gap: float | None = None
    for index in order[1 : CHAR_CHECK_LIMIT + 1]:
        if score - float(scores[index]) > CHAR_CHECK_RANGE:
            break
        margin = _char_margin(observed, winner, texts[int(index)], advance)
        char_gap = margin if char_gap is None else min(char_gap, margin)
    if char_gap is not None and char_gap <= cut_char:
        return WatermarkRead(model, score, gap, rival, False, "char_gap_below_threshold", char_gap)
    return WatermarkRead(model, score, gap, rival, True, "thresholds_passed", char_gap)
