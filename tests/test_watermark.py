"""Hidden packshot code stamp, app crop survival, and decode thresholds."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from embeddings import watermark
from embeddings.stamp_packshots import model_code_from_name, stamp_file
from embeddings.watermark import already_stamped, decode_watermark, hide_code


CODES = ["40724_001", "49438_006", "51586_012", "53649_008", "54161_013", "54634_002"]
SIBLINGS = [f"53483_{index:03d}" for index in range(1, 7)]


@pytest.fixture(autouse=True, scope="module")
def isolated_template_cache(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(watermark, "TEMPLATE_CACHE_PATH", tmp_path_factory.mktemp("wm") / "templates.npz")
        patch.setattr(watermark, "_TEMPLATE_CACHE", {})
        patch.setattr(watermark, "_CACHE_LOADED", False)
        yield


@pytest.fixture(scope="module")
def full_catalog() -> list[str]:
    rng = np.random.default_rng(32)
    families = rng.choice(np.arange(30000, 60000), size=900, replace=False)
    codes = [f"{family}_{color:03d}" for family in families for color in range(1, 4)]
    neighbors = [f"5348{digit}_003" for digit in range(10)]
    return list(dict.fromkeys(codes + neighbors + SIBLINGS))


def _packshot(color: tuple[int, int, int] = (233, 224, 225)) -> Image.Image:
    return Image.new("RGB", (1024, 1024), color)


def _screenshot(image: Image.Image, side: int = 795, quality: int = 75) -> Image.Image:
    buffer = BytesIO()
    image.resize((side, side), Image.Resampling.LANCZOS).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def test_stamp_starts_inside_the_app_crop() -> None:
    from embeddings.watermark import text_mask

    mask = np.asarray(text_mask((1024, 1024), "40724_001")) > 40
    ys, xs = np.where(mask)
    assert int(xs.min()) >= 12
    assert int(xs.max()) < 1012
    assert int(ys.max()) < 1024


def test_template_matches_the_stamp_mask() -> None:
    mask = np.asarray(watermark.text_mask((1024, 1024), "40724_001")) > 40
    top = watermark.CORNER_TOP + watermark.BAND_TOP
    expected = mask[top:, : watermark.BAND_WIDTH]
    assert np.array_equal(watermark.template_band("40724_001") > 0, expected)


def test_stamped_packshot_decodes_after_app_crop() -> None:
    stamped = hide_code(_packshot(), "40724_001")
    full = decode_watermark(stamped, CODES)
    cropped = stamped.crop((12, 0, 1012, 1024))
    assert cropped.size == (1000, 1024)
    read = decode_watermark(cropped, CODES)
    assert full.accepted is True
    assert read.model == "40724_001"
    assert read.accepted is True
    assert read.score >= 0.40
    assert read.gap > watermark.DEFAULT_MIN_GAP


def test_unmarked_packshot_is_rejected() -> None:
    read = decode_watermark(_packshot(), CODES)
    assert read.accepted is False
    assert read.reason in {"score_below_threshold", "gap_below_threshold"}


def test_full_catalog_accepts_the_stamped_sibling(full_catalog) -> None:
    read = decode_watermark(_screenshot(hide_code(_packshot(), "53483_003")), full_catalog)
    assert read.model == "53483_003"
    assert read.accepted is True
    assert sum(a != b for a, b in zip(read.model, read.runner_up)) == 1
    assert read.char_gap is not None and read.char_gap > watermark.DEFAULT_MIN_CHAR_GAP


def test_full_catalog_rejects_an_unstamped_screenshot(full_catalog) -> None:
    image = _packshot()
    draw = ImageDraw.Draw(image)
    draw.ellipse((300, 200, 720, 900), fill=(40, 38, 40))
    draw.rounded_rectangle((380, 930, 640, 1000), radius=30, fill=(150, 142, 145))
    read = decode_watermark(_screenshot(image), full_catalog)
    assert read.accepted is False
    assert read.reason == "score_below_threshold"


def test_character_check_rejects_an_ambiguous_sibling() -> None:
    stamped = hide_code(_packshot(), "53483_003")
    read = decode_watermark(stamped, SIBLINGS, char_cut=5.0)
    assert read.model == "53483_003"
    assert read.accepted is False
    assert read.reason == "char_gap_below_threshold"


def test_dark_overlay_beside_the_stamp_is_ignored() -> None:
    stamped = hide_code(_packshot(), "53483_003")
    ImageDraw.Draw(stamped).rounded_rectangle((370, 920, 700, 1005), radius=40, fill=(150, 142, 145))
    read = decode_watermark(_screenshot(stamped), SIBLINGS)
    assert read.model == "53483_003"
    assert read.accepted is True


def test_slightly_shifted_crop_still_decodes() -> None:
    shot = _screenshot(hide_code(_packshot(), "53483_003"))
    shifted = Image.new("RGB", shot.size, (255, 255, 255))
    shifted.paste(shot, (0, -3))
    read = decode_watermark(shifted, SIBLINGS)
    assert read.model == "53483_003"
    assert read.accepted is True


def test_dotted_catalog_code_matches_its_underscore_stamp() -> None:
    stamped = hide_code(_packshot(), "40724_R")
    read = decode_watermark(stamped, ["40724.R", "40724_R", *CODES])
    assert read.model == "40724.R"
    assert read.accepted is True
    assert read.runner_up != "40724_R"


def test_skip_onfeet_and_inspiration_names() -> None:
    assert model_code_from_name("40724_001.jpg") == "40724_001"
    assert model_code_from_name("40724_001_side.jpg") == "40724_001"
    assert model_code_from_name("40724_001_onfeet.jpg") is None
    assert model_code_from_name("40724_001_inspiration.jpg") is None


def test_configurable_thresholds_reject_a_passing_read(monkeypatch) -> None:
    stamped = hide_code(_packshot(), "40724_001")
    monkeypatch.setenv("WATERMARK_MIN_SCORE", "0.99")
    monkeypatch.setenv("WATERMARK_MIN_GAP", "0.50")
    monkeypatch.setenv("WATERMARK_MIN_CHAR_GAP", "0.30")
    from embeddings.watermark import min_char_gap, min_gap, min_score

    assert min_char_gap() == 0.30
    read = decode_watermark(stamped, CODES, score_cut=min_score(), gap_cut=min_gap())
    assert read.model == "40724_001"
    assert read.accepted is False


def test_stamp_file_is_idempotent(tmp_path) -> None:
    path = tmp_path / "40724_001.jpg"
    _packshot().save(path, format="JPEG", quality=95, subsampling=0)
    assert stamp_file(path) == "stamped"
    first = path.read_bytes()
    assert stamp_file(path) == "already"
    assert path.read_bytes() == first
    assert already_stamped(Image.open(path), "40724_001")
