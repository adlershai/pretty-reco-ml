"""Locate and decode V2 watermark copies."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from watermark_v2.coding import Codebook
from watermark_v2.config import CANVAS, CYCLE1, V2Config
from watermark_v2.pattern import data_length, integral_image, layout, luma

WORK_CELL = 8


@dataclass(frozen=True)
class CopyRead:
    copy: int
    model_id: int
    score: float
    margin: float
    z: float
    accepted: bool
    x: float = 0.0
    y: float = 0.0
    scale: float = 1.0


@dataclass(frozen=True)
class V2Read:
    model_id: int | None
    accepted: bool
    reason: str
    score: float = 0.0
    margin: float = 0.0
    copies: tuple[CopyRead, ...] = field(default_factory=tuple)
    z: float = 0.0
    present: bool = False


def make_codebook(model_ids, cfg: V2Config = CYCLE1) -> Codebook:
    return Codebook(model_ids, data_length(cfg))


def response_map(gray: np.ndarray, cell: int = WORK_CELL) -> np.ndarray:
    """Normalized differential response for a block whose top-left corner is each pixel."""
    half = cell // 2
    h, w = gray.shape[0] - cell + 1, gray.shape[1] - cell + 1
    ii = integral_image(gray)
    i2 = integral_image(gray.astype(np.float64) ** 2)

    def quad(dy, dx):
        return ii[dy + half : dy + half + h, dx + half : dx + half + w] - ii[dy : dy + h, dx + half : dx + half + w] \
            - ii[dy + half : dy + half + h, dx : dx + w] + ii[dy : dy + h, dx : dx + w]

    def full(t):
        return t[cell : cell + h, cell : cell + w] - t[:h, cell : cell + w] - t[cell : cell + h, :w] + t[:h, :w]

    n = float(cell * cell)
    diff = (quad(0, 0) + quad(half, half) - quad(0, half) - quad(half, 0)) / n
    mean = full(ii) / n
    std = np.sqrt(np.maximum(full(i2) / n - mean * mean, 0.0))
    # Blocks dominated by image content are down-weighted; flat blocks keep their sign strength.
    resp = diff / (std + 0.6)
    resp = resp / (1.0 + np.maximum(std - 6.0, 0.0) / 6.0)
    return np.clip(resp * 1.6, -1, 1).astype(np.float32)


def _sync_map(resp: np.ndarray, cfg: V2Config, copy: int, y_range, x_range) -> np.ndarray:
    sync_idx, _, signs = layout(cfg.grid, cfg.sync_cells, copy)
    y0, y1 = y_range
    x0, x1 = x_range
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    for idx, sign in zip(sync_idx, signs):
        dy, dx = (idx // cfg.grid) * WORK_CELL, (idx % cfg.grid) * WORK_CELL
        out += sign * resp[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
    return out / len(sync_idx)


def _sample(resp: np.ndarray, cfg: V2Config, y: int, x: int) -> np.ndarray:
    span = cfg.grid * WORK_CELL
    return resp[y : y + span : WORK_CELL, x : x + span : WORK_CELL].ravel()


def _chips(values: np.ndarray, cfg: V2Config, copy: int) -> np.ndarray:
    return values[layout(cfg.grid, cfg.sync_cells, copy)[1]]


def _judge(raw: np.ndarray, energy: float, length: int, book: Codebook, cfg: V2Config, copy: int, where) -> CopyRead:
    """Maximum-likelihood decode over the full catalog."""
    if energy < 1e-3:
        return CopyRead(copy, -1, 0.0, 0.0, 0.0, False, *where)
    zs = raw / np.sqrt(energy)
    top = np.argpartition(-zs, 1)[:2]
    best, second = (top[0], top[1]) if zs[top[0]] >= zs[top[1]] else (top[1], top[0])
    scale = np.sqrt(length)
    score, margin, z = float(zs[best] / scale), float((zs[best] - zs[second]) / scale), float(zs[best])
    ok = score >= cfg.min_score and margin >= cfg.min_margin and z >= cfg.min_z
    return CopyRead(copy, int(book.ids[best]), score, margin, z, ok, *where)


def _decide(chips, book, cfg, copy, where) -> CopyRead:
    return _judge(book.words[copy] @ chips, float((chips**2).sum()), len(chips), book, cfg, copy, where)


def _peaks(smap: np.ndarray, count: int, radius: int = 6):
    work = smap.copy()
    found = []
    for _ in range(count):
        idx = int(np.argmax(work))
        y, x = divmod(idx, work.shape[1])
        if not np.isfinite(work[y, x]):
            break
        found.append((float(work[y, x]), y, x))
        work[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1] = -np.inf
    return found


def _gray(image: Image.Image, factor: float) -> np.ndarray:
    w, h = image.size
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    return luma(np.asarray(image.resize(size, Image.Resampling.BILINEAR), dtype=np.float32))


def _search(gray, cfg, book, copy, y_range, x_range, factor, scale, peaks=3):
    span = cfg.grid * WORK_CELL
    max_y, max_x = gray.shape[0] - span, gray.shape[1] - span
    y0, y1 = max(0, int(y_range[0])), min(max_y, int(y_range[1])) + 1
    x0, x1 = max(0, int(x_range[0])), min(max_x, int(x_range[1])) + 1
    if y1 <= y0 or x1 <= x0:
        return None
    resp = response_map(gray[y0 : y1 + span - 1, x0 : x1 + span - 1])
    smap = _sync_map(resp, cfg, copy, (0, y1 - y0), (0, x1 - x0))
    best = None
    for _, py, px in _peaks(smap, peaks):
        chips = _chips(_sample(resp, cfg, py, px), cfg, copy)
        read = _decide(chips, book, cfg, copy, ((x0 + px) / factor, (y0 + py) / factor, scale))
        best = _better(best, (read, chips))
    return best


def _better(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return b if (b[0].accepted, b[0].z) > (a[0].accepted, a[0].z) else a


def _joint(found, book, cfg) -> CopyRead | None:
    """Pool soft evidence from both copies when neither is confident alone."""
    if found[0] is None or found[1] is None:
        return None
    (r0, c0), (r1, c1) = found
    raw = book.words[0] @ c0 + book.words[1] @ c1
    energy = float((c0**2).sum() + (c1**2).sum())
    read = _judge(raw, energy, len(c0) + len(c1), book, cfg, 2, (r0.x, r0.y, r0.scale))
    # Both copies must support the pooled identity.
    index = int(np.searchsorted(book.ids, read.model_id)) if read.model_id >= 0 else 0
    support = [float(book.words[k][index] @ c) / (np.sqrt((c**2).sum()) + 1e-6) for k, c in ((0, c0), (1, c1))]
    ok = read.z >= cfg.min_joint_z and min(support) >= 3.0 and read.margin >= cfg.min_margin
    return CopyRead(2, read.model_id, read.score, read.margin, read.z, ok, read.x, read.y, read.scale)


def _scale_steps(lo: float, hi: float, step: float):
    return [float(s) for s in np.arange(lo, hi + 1e-9, step)]


def _locate_other(rgb, cfg, book, anchor: CopyRead, copy: int, frame: float, origins):
    """Look for the second copy where the first one says it should be."""
    factor = frame / (CANVAS * anchor.scale)
    gray = _gray(rgb, factor)
    (ax, ay), (ox, oy) = origins[anchor.copy], origins[copy]
    ex, ey = anchor.x * factor + ox - ax, anchor.y * factor + oy - ay
    return _search(gray, cfg, book, copy, (ey - 6, ey + 6), (ex - 6, ex + 6), factor, anchor.scale)


def _refine(rgb, cfg, book, found, frame, origins):
    """Re-read both copies at nearby scales around the strongest candidate."""
    anchor = max((f[0] for f in found if f is not None), key=lambda r: r.z)
    span = cfg.grid * WORK_CELL
    for delta in (-0.01, -0.005, 0.005, 0.01):
        scale = anchor.scale * (1 + delta)
        factor = frame / (CANVAS * scale)
        gray = _gray(rgb, factor)
        half = span / 2
        cx, cy = (anchor.x + cfg.side * anchor.scale / 2) * factor, (anchor.y + cfg.side * anchor.scale / 2) * factor
        ax, ay = origins[anchor.copy]
        trial = [None, None]
        for copy, (ox, oy) in enumerate(origins):
            ex, ey = cx - half + ox - ax, cy - half + oy - ay
            trial[copy] = _search(gray, cfg, book, copy, (ey - 5, ey + 5), (ex - 5, ex + 5), factor, scale, peaks=1)
        yield trial


def decode(image: Image.Image, book: Codebook, cfg: V2Config = CYCLE1) -> V2Read:
    rgb = image.convert("RGB")
    w, h = rgb.size
    work = WORK_CELL / cfg.cell
    frame = CANVAS * work
    origins = [(x * work, y * work) for x, y in cfg.origins()]
    best = [None, None]
    joint = None

    if 0.8 <= w / h <= 1.6:
        base = max(w, h)
        tol = cfg.offset_tolerance * frame
        count = int(round(cfg.scale_tolerance / 0.02))
        steps = [1.0] + [1 + s * 0.02 * k for k in range(1, count + 1) for s in (-1, 1)]
        windows = []
        for step in steps:
            windows.append((base * step, tol))
    else:
        lo, hi = cfg.page_scales
        windows = [(w * s, None) for s in _scale_steps(lo, hi, 0.025)]

    for side, tol in windows:
        scale = side / CANVAS
        factor = frame / side
        gray = _gray(rgb, factor)
        gh, gw = gray.shape
        found = [None, None]
        for copy, (ox, oy) in enumerate(origins):
            if tol is not None:
                # Anchor each copy to its own corner so partial crops stay in range.
                ex = ox if copy == 0 else gw - (frame - ox)
                ey = oy if copy == 0 else gh - (frame - oy)
                found[copy] = _search(gray, cfg, book, copy, (ey - tol, ey + tol), (ex - tol, ex + tol), factor, scale)
            else:
                # No layout assumed: any height, and any horizontal placement of the canvas.
                slack = max(0.0, gw - frame)
                found[copy] = _search(gray, cfg, book, copy, (0, gh), (ox - 10, ox + slack + 10), factor, scale, peaks=2)
            best[copy] = _better(best[copy], found[copy])
        hits = [f[0] for f in found if f is not None and f[0].accepted]
        if hits:
            for copy in (0, 1):
                if found[copy] is None or not found[copy][0].accepted:
                    best[copy] = _better(best[copy], _locate_other(rgb, cfg, book, hits[0], copy, frame, origins))
            break
        pooled = _joint(found, book, cfg)
        if pooled is not None and (joint is None or pooled.z > joint.z):
            joint = pooled
    else:
        if any(b is not None and b[0].z >= 4.8 for b in best):
            for trial in _refine(rgb, cfg, book, best, frame, origins):
                for copy in (0, 1):
                    best[copy] = _better(best[copy], trial[copy])
                pooled = _joint(trial, book, cfg)
                if pooled is not None and (joint is None or (pooled.accepted, pooled.z) > (joint.accepted, joint.z)):
                    joint = pooled

    copies = tuple(b[0] for b in best if b is not None)
    if not copies:
        return V2Read(None, False, "no_search_area")
    z = max([c.z for c in copies] + ([joint.z] if joint is not None else []))
    present = z >= cfg.present_z
    good = [c for c in copies if c.accepted]
    if len({c.model_id for c in good}) > 1:
        return V2Read(None, False, "copies_disagree", good[0].score, good[0].margin, copies, z, True)
    if good:
        top = max(good, key=lambda c: c.z)
        return V2Read(top.model_id, True, "accepted", top.score, top.margin, copies, z, True)
    if joint is not None and joint.accepted:
        return V2Read(joint.model_id, True, "accepted_joint", joint.score, joint.margin, copies, z, True)
    top = max(copies, key=lambda c: c.z)
    return V2Read(None, False, "below_threshold", top.score, top.margin, copies, z, present)
