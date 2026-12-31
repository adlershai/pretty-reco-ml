"""Payload coding: model_id + CRC, protected by a linear error-correcting code."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from watermark_v2.config import CRC_BITS, ID_BITS, MAX_ID, SEED

__all__ = ["CRC_POLY", "MAX_ID", "Codebook", "crc10", "encode", "payload_bits", "payload_valid"]

CRC_POLY = 0x233  # CRC-10


def crc10(value: int) -> int:
    crc = 0x3FF
    for shift in range(ID_BITS - 1, -1, -1):
        top = (crc >> (CRC_BITS - 1)) & 1
        crc = (crc << 1) & 0x3FF
        if top ^ ((value >> shift) & 1):
            crc ^= CRC_POLY
    return crc


def payload_bits(model_id: int) -> np.ndarray:
    if not 0 <= model_id <= MAX_ID:
        raise ValueError(f"model_id {model_id} does not fit in {ID_BITS} bits")
    word = (model_id << CRC_BITS) | crc10(model_id)
    total = ID_BITS + CRC_BITS
    return np.array([(word >> (total - 1 - i)) & 1 for i in range(total)], dtype=np.uint8)


def payload_valid(bits: np.ndarray) -> int | None:
    word = 0
    for bit in bits:
        word = (word << 1) | int(bit)
    model_id, check = word >> CRC_BITS, word & 0x3FF
    return model_id if crc10(model_id) == check else None


@lru_cache(maxsize=8)
def generator(length: int, copy: int) -> np.ndarray:
    """Generator matrix of a random linear code, one independent code per copy."""
    rng = np.random.default_rng(SEED * 1000 + copy)
    total = ID_BITS + CRC_BITS
    matrix = rng.integers(0, 2, size=(total, length), dtype=np.uint8)
    whitening = rng.integers(0, 2, size=length, dtype=np.uint8)
    return np.vstack([matrix, whitening])


def encode(model_id: int, length: int, copy: int) -> np.ndarray:
    """Return coded chips in {-1, +1}."""
    gen = generator(length, copy)
    bits = (payload_bits(model_id).astype(np.int32) @ gen[:-1].astype(np.int32)) % 2
    bits = bits ^ gen[-1]
    return (bits.astype(np.float32) * 2.0) - 1.0


class Codebook:
    """Codewords for every identity in the full catalog."""

    def __init__(self, model_ids, length: int):
        self.ids = np.array(sorted({int(i) for i in model_ids if 0 <= int(i) <= MAX_ID}), dtype=np.int64)
        if self.ids.size < 2:
            raise ValueError("V2 codebook needs at least two in-range model ids")
        payload = np.stack([payload_bits(int(i)) for i in self.ids]).astype(np.float32)
        self.words = []
        for copy in (0, 1):
            gen = generator(length, copy)
            bits = np.rint(payload @ gen[:-1].astype(np.float32)).astype(np.int32) % 2
            bits = bits ^ gen[-1]
            self.words.append(bits.astype(np.float32) * 2.0 - 1.0)
