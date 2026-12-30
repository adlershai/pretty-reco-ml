"""Watermark accept, online Top-10 filter, and unknown fallback."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from embeddings.catalog_index import CatalogIndex
from embeddings.identify import identify_image, online_top10
from embeddings.shop_crop import pink_packshot_crop, select_shop_packshot
from embeddings.vision_encoder import EMBEDDING_DIMENSION
from embeddings.watermark import WatermarkRead, hide_code
from evaluation.image_match import CatalogImage, ModelHit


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


def _catalog(extra: list[tuple[str, list[float], int | None]] | None = None) -> CatalogIndex:
    rows = []
    models = [
        ("40724_001", [0.0, 1.0, 0.0], 1),
        ("49438_006", [0.2, 0.8, 0.0], 2),
        ("51586_012", [1.0, 0.0, 0.0], 3),
        ("53649_008", [0.1, 0.9, 0.1], 4),
        ("54161_013", [0.0, 0.7, 0.3], 5),
        ("54634_002", [0.3, 0.7, 0.0], 6),
    ]
    for model, vector, model_id in models + (extra or []):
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


def _stamped(code: str) -> Image.Image:
    return hide_code(Image.new("RGB", (1024, 1024), (233, 224, 225)), code)


def test_stamp_shared_by_distinct_models_falls_back() -> None:
    catalog = _catalog([("40724_W", [0.0, 1.0, 0.1], 1828), ("40724.W", [0.0, 1.0, 0.2], 2494)])
    for online in ({"40724.W"}, {"40724_W"}):
        payload = identify_image(_stamped("40724_W"), FakeEncoder(), catalog, online_loader=lambda: online)
        assert payload["watermark"]["accepted"] is False
        assert payload["watermark"]["reason"] == "ambiguous_stamp"
        assert payload["match"] is None
        assert payload["status"] == "needs_verification"
        assert {row["model"] for row in payload["candidates"]} == online


def test_stamp_shared_by_one_model_id_uses_the_online_spelling() -> None:
    catalog = _catalog([("40724_R", [0.0, 1.0, 0.1], 27), ("40724.R", [0.0, 1.0, 0.2], 27)])
    payload = identify_image(_stamped("40724_R"), FakeEncoder(), catalog, online_loader=lambda: {"40724.R"})
    assert payload["status"] == "match"
    assert payload["match"]["model"] == "40724.R"
    assert payload["match"]["model_id"] == 27


def test_single_dotted_code_matches_its_underscore_stamp() -> None:
    catalog = _catalog([("35663.MH", [0.0, 1.0, 0.1], 40)])
    payload = identify_image(_stamped("35663_MH"), FakeEncoder(), catalog, online_loader=lambda: {"35663.MH"})
    assert payload["status"] == "match"
    assert payload["match"]["model"] == "35663.MH"


def _shifted_shop_page() -> Image.Image:
    image = Image.new("RGB", (780, 1688), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 779, 110), fill=(20, 20, 22))
    image.paste(_stamped("40724_001").resize((640, 640), Image.Resampling.LANCZOS), (70, 230))
    for box in ((75, 890, 376, 1190), (400, 890, 704, 1190), (75, 1238, 376, 1440), (400, 1238, 704, 1440)):
        draw.rectangle(box, fill=(242, 236, 237))
    return image


def _record_fallback(monkeypatch) -> list[Image.Image]:
    seen: list[Image.Image] = []

    def fake_search(crop, _encoder, _catalog, *, top):
        seen.append(crop)
        return [ModelHit(1, "49438_006", 0.9, "main", 0.9, 2)]

    monkeypatch.setattr("embeddings.identify.frozen_d_available", lambda: True)
    monkeypatch.setattr("embeddings.identify.search_frozen_d", fake_search)
    return seen


def test_fallback_uses_the_selected_pink_crop(monkeypatch) -> None:
    image = _shifted_shop_page()
    shop = select_shop_packshot(image)
    pink_crop, pink_box = pink_packshot_crop(image)
    assert shop.box is not None and shop.box.as_list() != pink_box.as_list()
    seen = _record_fallback(monkeypatch)
    payload = identify_image(image, FakeEncoder(), _catalog(), online_loader=lambda: {"49438_006"})
    assert payload["watermark"]["target"] == "pink_hero"
    assert payload["watermark"]["reason"] == "model_offline"
    assert payload["preprocessing"]["crop"] == pink_box.as_list()
    assert payload["preprocessing"]["reason"] == "pink_hero"
    assert seen[0].tobytes() == pink_crop.tobytes()


def test_fallback_keeps_the_shop_crop_when_pink_is_not_selected(monkeypatch) -> None:
    image = _shifted_shop_page()
    shop = select_shop_packshot(image)
    reads = iter([
        WatermarkRead("40724_001", 0.2, 0.01, "49438_006", False, "score_below_threshold"),
        WatermarkRead("40724_001", 0.1, 0.01, "49438_006", False, "score_below_threshold"),
    ])
    monkeypatch.setattr("embeddings.identify._decode", lambda _image, _codes: next(reads))
    seen = _record_fallback(monkeypatch)
    payload = identify_image(image, FakeEncoder(), _catalog(), online_loader=lambda: {"49438_006"})
    assert payload["watermark"]["target"] == f"shop_{shop.selected}"
    assert payload["preprocessing"]["crop"] == shop.box.as_list()
    assert seen[0].tobytes() == shop.crop.tobytes()


def test_v2_packshot_matches_before_v1() -> None:
    from watermark_v2.embed import embed

    image = embed(Image.new("RGB", (1024, 1024), (233, 224, 225)), 1)
    payload = identify_image(image, FakeEncoder(), _catalog(), online_loader=lambda: {"40724_001"})
    assert payload["status"] == "match"
    assert payload["match"]["model"] == "40724_001"
    assert payload["watermark"]["version"] == "v2"
    assert payload["watermark"]["accepted"] is True


def test_failed_v2_read_skips_v1(monkeypatch) -> None:
    from watermark_v2.detect import V2Read

    monkeypatch.setattr(
        "embeddings.identify.decode_v2",
        lambda *_args, **_kwargs: V2Read(None, False, "below_threshold", z=5.6, present=True),
    )
    called = []
    monkeypatch.setattr("embeddings.identify._decode", lambda *_args: called.append(1))
    image = hide_code(Image.new("RGB", (1024, 1024), (233, 224, 225)), "40724_001")
    payload = identify_image(image, FakeEncoder(), _catalog(), online_loader=lambda: {"40724_001"})
    assert called == []
    assert payload["watermark"]["version"] == "v2"
    assert payload["watermark"]["accepted"] is False
    assert payload["status"] != "match"


def test_offline_v2_falls_back_without_trying_v1() -> None:
    from watermark_v2.embed import embed

    image = embed(Image.new("RGB", (1024, 1024), (233, 224, 225)), 1)
    payload = identify_image(image, FakeEncoder(), _catalog(), online_loader=lambda: {"49438_006"})
    assert payload["watermark"]["version"] == "v2"
    assert payload["watermark"]["accepted"] is False
    assert payload["watermark"]["reason"] == "model_offline"
    assert payload["status"] != "match"


def test_disagreeing_v2_copies_do_not_commit(monkeypatch) -> None:
    from watermark_v2.detect import V2Read

    monkeypatch.setattr(
        "embeddings.identify.decode_v2",
        lambda *_args, **_kwargs: V2Read(None, False, "copies_disagree", z=7.0, present=True),
    )
    called = []
    monkeypatch.setattr("embeddings.identify._decode", lambda *_args: called.append(1))
    payload = identify_image(
        Image.new("RGB", (1024, 1024), (233, 224, 225)),
        FakeEncoder(),
        _catalog(),
        online_loader=lambda: {"40724_001"},
    )
    assert called == []
    assert payload["match"] is None
    assert payload["watermark"]["reason"] == "copies_disagree"


def test_v1_packshot_still_matches_when_v2_is_absent() -> None:
    image = hide_code(Image.new("RGB", (1024, 1024), (233, 224, 225)), "40724_001")
    payload = identify_image(image, FakeEncoder(), _catalog(), online_loader=lambda: {"40724_001"})
    assert payload["status"] == "match"
    assert payload["watermark"]["version"] == "v1"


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
