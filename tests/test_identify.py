"""Watermark accept, online Top-10 filter, and unknown fallback."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from embeddings.catalog_index import CatalogIndex
from embeddings.identify import identify_image, online_spelling, online_top10
from embeddings.vision_encoder import EMBEDDING_DIMENSION
from embeddings.watermark import WatermarkRead, hide_code
from evaluation.image_match import CatalogImage


def _unit(values: list[float], dim: int = EMBEDDING_DIMENSION) -> np.ndarray:
    array = np.zeros(dim, dtype=np.float32)
    take = min(len(values), dim)
    array[:take] = np.asarray(values[:take], dtype=np.float32)
    return array / np.linalg.norm(array)


class FakeEncoder:
    embedding_model = "google/siglip-base-patch16-224"
    embedding_dimension = EMBEDDING_DIMENSION

    def encode_batch(self, images):
        vectors = []
        for image in images:
            array = np.asarray(image.convert("RGB"), dtype=np.float32)
            mean = float(array.mean())
            if mean > 180:
                vectors.append(_unit([0.0, 1.0, 0.0]))
            else:
                vectors.append(_unit([1.0, 0.0, 0.0]))
        return np.stack(vectors, axis=0)

    def classify_relevance(self, _vector: np.ndarray) -> tuple[str, dict[str, float]]:
        return "footwear", {"footwear": 0.4, "irrelevant": 0.1}

    def classify_scene(self, _vector: np.ndarray) -> tuple[str, dict[str, float]]:
        return "shoe", {"footwear": 0.4, "irrelevant": 0.1, "order": 0.05, "garbage": 0.05}


def _catalog() -> CatalogIndex:
    rows = []
    models = [
        ("40724_001", [0.0, 1.0, 0.0], 1),
        ("49438_006", [0.2, 0.8, 0.0], 2),
        ("51586_012", [1.0, 0.0, 0.0], 3),
        ("53649_008", [0.1, 0.9, 0.1], 4),
        ("54161_013", [0.0, 0.7, 0.3], 5),
        ("54634_002", [0.3, 0.7, 0.0], 6),
    ]
    for model, vector, model_id in models:
        rows.append(
            CatalogImage(
                model=model,
                image_type="main",
                embedding=_unit(vector),
                model_id=model_id,
                embedding_model="google/siglip-base-patch16-224",
                embedding_dimension=EMBEDDING_DIMENSION,
            )
        )
    return CatalogIndex.from_rows(rows)


def test_online_top10_keeps_only_online_codes_from_the_first_ten() -> None:
    candidates = [{"model": f"M{i}"} for i in range(12)]
    online = {"M1", "M3", "M11"}
    kept = online_top10(candidates, online)
    assert [row["model"] for row in kept] == ["M1", "M3"]


def test_watermark_hit_returns_online_code(monkeypatch) -> None:
    image = hide_code(Image.new("RGB", (1024, 1024), (233, 224, 225)), "40724_001")
    monkeypatch.setattr(
        "embeddings.identify.load_online_models",
        lambda: {"40724_001", "49438_006"},
    )
    payload = identify_image(
        image,
        FakeEncoder(),
        _catalog(),
        online_loader=lambda: {"40724_001", "49438_006"},
    )
    assert payload["status"] == "match"
    assert payload["match"]["model"] == "40724_001"
    assert payload["verifier"] is None
    assert payload["watermark"]["accepted"] is True


def test_pink_retry_reads_hero_after_failed_decode() -> None:
    image = Image.new("RGB", (945, 2048), (248, 248, 248))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 944, 360), fill=(20, 20, 22))
    draw.rectangle((0, 380, 944, 470), fill=(255, 255, 255))
    hero = hide_code(Image.new("RGB", (1024, 1024), (233, 224, 225)), "40724_001")
    image.paste(hero.resize((795, 795), Image.Resampling.LANCZOS), (75, 500))
    payload = identify_image(
        image,
        FakeEncoder(),
        _catalog(),
        online_loader=lambda: {"40724_001", "49438_006"},
    )
    assert payload["status"] == "match"
    assert payload["match"]["model"] == "40724_001"
    assert payload["watermark"]["accepted"] is True
    assert payload["watermark"]["target"] == "pink_hero"


def test_decoded_stamp_uses_the_online_spelling() -> None:
    read = WatermarkRead("40724_R", 0.7, 0.02, "40724_S", True, "thresholds_passed")
    codes = ["40724_R", "40724.R", "40724_S"]
    assert online_spelling(read, codes, {"40724.R"}).model == "40724.R"
    assert online_spelling(read, codes, {"40724_S"}).model == "40724_R"


def test_offline_watermark_falls_back_and_filters_top10(monkeypatch) -> None:
    image = Image.new("RGB", (200, 500), (20, 20, 22))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 90, 199, 279), fill=(236, 228, 230))
    payload = identify_image(
        image,
        FakeEncoder(),
        _catalog(),
        online_loader=lambda: {"49438_006"},
    )
    assert payload["watermark"]["accepted"] is False
    assert payload["status"] in {"needs_verification", "uncertain"}
    assert all(row["model"] == "49438_006" for row in payload["candidates"])
    assert len(payload["candidates"]) <= 10


def test_no_online_code_is_unknown() -> None:
    image = Image.new("RGB", (200, 500), (20, 20, 22))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 90, 199, 279), fill=(236, 228, 230))
    payload = identify_image(
        image,
        FakeEncoder(),
        _catalog(),
        online_loader=lambda: {"NOT_IN_CATALOG"},
    )
    assert payload["status"] == "uncertain"
    assert payload["candidates"] == []
    assert payload["match"] is None
