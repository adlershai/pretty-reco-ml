"""Hidden packshot code stamp, app crop survival, and decode thresholds."""

from __future__ import annotations

from PIL import Image

from embeddings.stamp_packshots import model_code_from_name, stamp_file
from embeddings.watermark import already_stamped, decode_watermark, hide_code


CODES = ["40724_001", "49438_006", "51586_012", "53649_008", "54161_013", "54634_002"]


def _packshot(color: tuple[int, int, int] = (233, 224, 225)) -> Image.Image:
    return Image.new("RGB", (1024, 1024), color)


def test_stamp_starts_inside_the_app_crop() -> None:
    from embeddings.watermark import text_mask
    import numpy as np

    mask = np.asarray(text_mask((1024, 1024), "40724_001")) > 40
    ys, xs = np.where(mask)
    assert int(xs.min()) >= 12
    assert int(xs.max()) < 1012
    assert int(ys.max()) < 1024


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
    assert read.gap > 0.08


def test_unmarked_packshot_is_rejected() -> None:
    read = decode_watermark(_packshot(), CODES)
    assert read.accepted is False
    assert read.reason in {"score_below_threshold", "gap_below_threshold"}


def test_skip_onfeet_and_inspiration_names() -> None:
    assert model_code_from_name("40724_001.jpg") == "40724_001"
    assert model_code_from_name("40724_001_side.jpg") == "40724_001"
    assert model_code_from_name("40724_001_onfeet.jpg") is None
    assert model_code_from_name("40724_001_inspiration.jpg") is None


def test_configurable_thresholds_reject_a_passing_read(monkeypatch) -> None:
    stamped = hide_code(_packshot(), "40724_001")
    monkeypatch.setenv("WATERMARK_MIN_SCORE", "0.99")
    monkeypatch.setenv("WATERMARK_MIN_GAP", "0.50")
    from embeddings.watermark import min_gap, min_score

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
