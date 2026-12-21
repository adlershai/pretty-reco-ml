"""Frozen D ranking for shop-screenshot fallback. Weights stay 0.70 / 0.15 / 0.15."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data.config import LOCAL_ROOT
from embeddings.catalog_index import CatalogIndex
from embeddings.vision_encoder import VisionEncoder
from evaluation.combined_similarity import CONFIGS, normalize_rows, project_matrix, rank_combined
from evaluation.image_match import ModelHit
from training.metric_projection import LinearProjection

logger = logging.getLogger("embeddings.frozen_d")

CYCLE1_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "projections" / "cycle1"
CHECKPOINT_SHA256 = {
    "sub_category": "231A5B0D2C39336D5B56B0C1D34EA4AE88AE08C538CFC9900E7382F35318EF53",
    "toe_shape": "8956F9E21697320834443F4D41A1DBB657D8DC529FFCD7B8E3B05812715E3F85",
}
WEIGHTS = CONFIGS["D"]

_MODELS: dict[str, LinearProjection] | None = None
_CATALOG_KEY: tuple[int, int] | None = None
_CATEGORY_MATRIX: np.ndarray | None = None
_TOE_MATRIX: np.ndarray | None = None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest().upper()


def load_projection(name: str) -> LinearProjection:
    path = CYCLE1_DIR / f"{name}_cycle1.pt"
    digest = file_sha256(path)
    expected = CHECKPOINT_SHA256[name]
    if digest != expected:
        raise RuntimeError(f"{path.name} SHA256 {digest} does not match frozen {expected}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config") or {}
    model = LinearProjection(
        int(config.get("input_dim") or 768),
        int(config.get("output_dim") or 128),
        bias=bool(config.get("bias", True)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def projections() -> dict[str, LinearProjection]:
    global _MODELS
    if _MODELS is None:
        _MODELS = {
            "sub_category": load_projection("sub_category"),
            "toe_shape": load_projection("toe_shape"),
        }
    return _MODELS


def catalog_matrices(catalog: CatalogIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    global _CATALOG_KEY, _CATEGORY_MATRIX, _TOE_MATRIX
    visual = normalize_rows(catalog.matrix)
    key = (id(catalog), int(visual.shape[0]))
    if _CATALOG_KEY != key or _CATEGORY_MATRIX is None or _TOE_MATRIX is None:
        models = projections()
        _CATEGORY_MATRIX = project_matrix(models["sub_category"], visual)
        _TOE_MATRIX = project_matrix(models["toe_shape"], visual)
        _CATALOG_KEY = key
    return visual, _CATEGORY_MATRIX, _TOE_MATRIX


def search_frozen_d(
    image,
    encoder: VisionEncoder,
    catalog: CatalogIndex,
    *,
    top: int = 10,
) -> list[ModelHit]:
    models = projections()
    visual, category_matrix, toe_matrix = catalog_matrices(catalog)
    query_visual = normalize_rows(encoder.encode_batch([image.convert("RGB")])[0])
    query_category = project_matrix(models["sub_category"], query_visual)
    query_toe = project_matrix(models["toe_shape"], query_visual)
    hits = rank_combined(
        query_visual,
        query_category,
        query_toe,
        catalog.rows,
        visual,
        category_matrix,
        toe_matrix,
        WEIGHTS,
    )
    ranked: list[ModelHit] = []
    for hit in hits[: max(0, int(top))]:
        ranked.append(
            ModelHit(
                rank=int(hit.rank),
                model=str(hit.model),
                model_score=float(hit.score),
                best_image_type=str(hit.image_type),
                best_image_similarity=float(hit.visual),
                model_id=hit.model_id,
            )
        )
    return ranked


def frozen_d_available() -> bool:
    try:
        projections()
        return True
    except Exception:
        logger.exception("frozen D checkpoints unavailable")
        return False
