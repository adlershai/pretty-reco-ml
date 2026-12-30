"""V2 packshot stamp leaves V1 files and non-packshot views alone."""

from __future__ import annotations

from PIL import Image

from embeddings.watermark import hide_code
from watermark_v2.detect import decode, make_codebook
from watermark_v2.stamp_packshots import stamp_file


def test_v2_stamp_writes_a_readable_id(tmp_path) -> None:
    path = tmp_path / "40724_001.jpg"
    Image.new("RGB", (1024, 1024), (233, 224, 225)).save(path, quality=95)
    ids = {"40724_001": 1, "49438_006": 2}
    book = make_codebook(ids.values())
    assert stamp_file(path, ids, book) == "stamped"
    read = decode(Image.open(path), book)
    assert read.accepted and read.model_id == 1
    assert stamp_file(path, ids, book) == "already"


def test_v2_stamp_leaves_a_v1_file_unchanged(tmp_path) -> None:
    path = tmp_path / "40724_001.jpg"
    hide_code(Image.new("RGB", (1024, 1024), (233, 224, 225)), "40724_001").save(path, quality=95)
    before = path.read_bytes()
    ids = {"40724_001": 1, "49438_006": 2}
    assert stamp_file(path, ids, make_codebook(ids.values())) == "already_v1"
    assert path.read_bytes() == before


def test_v2_stamp_skips_onfeet(tmp_path) -> None:
    path = tmp_path / "40724_001_onfeet.jpg"
    Image.new("RGB", (1024, 1024), (233, 224, 225)).save(path, quality=95)
    ids = {"40724_001": 1, "49438_006": 2}
    assert stamp_file(path, ids, make_codebook(ids.values())) == "skip"
