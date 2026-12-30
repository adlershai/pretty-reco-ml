"""Configuration for the V2 packshot watermark."""

from __future__ import annotations

from dataclasses import dataclass

CANVAS = 1024
MARGIN_X = 50
CENTERS_Y = (250, 774)
SEED = 37
ID_BITS = 14
CRC_BITS = 10
MAX_ID = (1 << ID_BITS) - 1


@dataclass(frozen=True)
class V2Config:
    name: str = "blocks"
    grid: int = 11
    cell: int = 22
    sync_cells: int = 37
    amplitude: float = 1.0
    texture_gain: float = 0.5
    max_amplitude: float = 4.0
    softness: float = 3.0
    # Acceptance thresholds, fixed before the final comparison.
    min_score: float = 0.6
    min_margin: float = 0.15
    min_z: float = 6.0
    min_joint_z: float = 6.5
    # A read at or above this z is treated as a V2 image even when it is not accepted.
    present_z: float = 5.5
    # Search range.
    scale_tolerance: float = 0.06
    offset_tolerance: float = 0.08
    page_scales: tuple[float, float] = (0.70, 1.0)

    @property
    def side(self) -> int:
        return self.grid * self.cell

    def origins(self) -> tuple[tuple[int, int], tuple[int, int]]:
        half = self.side // 2
        return (MARGIN_X, CENTERS_Y[0] - half), (CANVAS - MARGIN_X - self.side, CENTERS_Y[1] - half)


CYCLE1 = V2Config()
