"""Linear projection used by frozen D ranking."""

from __future__ import annotations

import torch
from torch import nn

from embeddings.vision_encoder import EMBEDDING_DIMENSION


class LinearProjection(nn.Module):
    """One linear map, then L2 normalization."""

    def __init__(self, input_dim: int = EMBEDDING_DIMENSION, output_dim: int = 128, *, bias: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=bias)

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        projected = self.linear(vectors)
        return nn.functional.normalize(projected, p=2, dim=-1)
