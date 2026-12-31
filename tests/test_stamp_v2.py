"""V2 packshot stamp leaves V1 files and non-packshot views alone."""

from __future__ import annotations

from PIL import Image

from embeddings.watermark import hide_code
from watermark_v2.detect import decode, make_codebook
from watermark_v2.stamp_packshots import registry_ids, resolve_model_id, stamp_file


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


def test_v2_stamp_resolves_only_exact_and_listed_legacy_codes() -> None:
    ids = {"35663.I": 11, "40724.R": 12, "48627_G": 13, "48627_H": 14, "40724_001": 1}
    assert resolve_model_id("35663_I", ids) == 11
    assert resolve_model_id("40724_R", ids) == 12
    assert resolve_model_id("48627_G", ids) == 13
    assert resolve_model_id("48627_H", ids) == 14
    assert resolve_model_id("40724_001", ids) == 1
    assert resolve_model_id("35663.I", ids) == 11
    assert resolve_model_id("40724.R", ids) == 12
    assert resolve_model_id("35663_XX", ids) is None
    assert resolve_model_id("40724.001", ids) is None


def test_registry_ids_reads_model_codes_proc() -> None:
    class FakeClient:
        def proc(self, name, value=None):
            assert name == "get_reco_model_codes"
            return [{"id": 9, "model": "40724_001"}, {"id": 11, "model": "35663.I"}]

    assert registry_ids(FakeClient()) == {"40724_001": 9, "35663.I": 11}


def test_v2_stamp_reports_an_unresolved_model(tmp_path) -> None:
    path = tmp_path / "99999_999.jpg"
    Image.new("RGB", (1024, 1024), (233, 224, 225)).save(path, quality=95)
    ids = {"40724_001": 1, "49438_006": 2}
    assert stamp_file(path, ids, make_codebook(ids.values())) == "unresolved"


def test_v2_stamp_skips_onfeet(tmp_path) -> None:
    path = tmp_path / "40724_001_onfeet.jpg"
    Image.new("RGB", (1024, 1024), (233, 224, 225)).save(path, quality=95)
    ids = {"40724_001": 1, "49438_006": 2}
    assert stamp_file(path, ids, make_codebook(ids.values())) == "skip"
