"""Layout of sync and data cells in one V2 copy."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from watermark_v2.config import SEED, V2Config


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def integral_image(a: np.ndarray) -> np.ndarray:
    out = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.float64)
    out[1:, 1:] = a.cumsum(axis=0, dtype=np.float64).cumsum(axis=1)
    return out


def blur(a: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return a
    pad = np.pad(a, radius, mode="edge")
    ii = integral_image(pad)
    k = 2 * radius + 1
    h, w = a.shape
    return ((ii[k : k + h, k : k + w] - ii[:h, k : k + w] - ii[k : k + h, :w] + ii[:h, :w]) / (k * k)).astype(np.float32)


@lru_cache(maxsize=16)
def layout(grid: int, sync_cells: int, copy: int):
    rng = np.random.default_rng(SEED + 17 * copy)
    order = rng.permutation(grid * grid)
    sync_idx = np.sort(order[:sync_cells])
    data_idx = np.sort(order[sync_cells:])
    signs = np.where(np.arange(sync_cells) % 2 == 0, 1.0, -1.0).astype(np.float32)
    rng.shuffle(signs)
    return sync_idx, data_idx, signs


def data_length(cfg: V2Config) -> int:
    return cfg.grid * cfg.grid - cfg.sync_cells


def cell_values(cfg: V2Config, chips: np.ndarray, copy: int) -> np.ndarray:
    sync_idx, data_idx, signs = layout(cfg.grid, cfg.sync_cells, copy)
    values = np.zeros(cfg.grid * cfg.grid, dtype=np.float32)
    values[sync_idx] = signs
    values[data_idx] = chips
    return values.reshape(cfg.grid, cfg.grid)


def block_shape(cell: int) -> np.ndarray:
    half = cell // 2
    shape = np.ones((cell, cell), dtype=np.float32)
    shape[:half, half:] = -1
    shape[half:, :half] = -1
    return shape


def render(cfg: V2Config, chips: np.ndarray, copy: int) -> np.ndarray:
    values = cell_values(cfg, chips, copy)
    tile = np.kron(values, block_shape(cfg.cell)).astype(np.float32)
    radius = int(round(cfg.softness))
    if radius:
        tile = blur(blur(tile, radius), radius)
    return tile
