"""Detail backfill URL order and batch failure handling. No downloads."""

from embeddings.backfill_detail import detail_urls, persist_detail_batch, refresh_failed


def test_dotted_model_tries_the_underscore_detail_filename() -> None:
    urls = detail_urls("40724.R")
    assert urls == [
        "https://media.adler.co.il/app/products/40724.R_det.jpg",
        "https://media.adler.co.il/app/products/40724_R_det.jpg",
    ]


def test_underscore_model_has_one_detail_url() -> None:
    assert detail_urls("49166_008") == [
        "https://media.adler.co.il/app/products/49166_008_det.jpg"
    ]


class _BrokenEncoder:
    def encode_batch(self, images):
        raise RuntimeError("batch encode failed")

    def encode(self, image):
        if image == b"bad":
            raise RuntimeError("encode failed")
        return image


def _item(name: str, payload: bytes) -> tuple[int, str, dict]:
    return (
        1,
        name,
        {"url": f"https://example/{name}_det.jpg", "alias": False, "sha256": name, "bytes": payload},
    )


def test_one_bad_image_does_not_drop_the_rest_of_the_batch() -> None:
    written_payloads = []

    def write(_model_id, code, _item, vector) -> None:
        if code == "write-fail":
            raise RuntimeError("db down")
        written_payloads.append((code, vector))

    def decode(payload: bytes):
        if payload == b"undecodable":
            raise ValueError("INVALID_IMAGE")
        return payload

    wrote, failed = persist_detail_batch(
        [
            _item("ok", b"good"),
            _item("decode-fail", b"undecodable"),
            _item("encode-fail", b"bad"),
            _item("write-fail", b"also-good"),
        ],
        encoder=_BrokenEncoder(),
        write=write,
        decode=decode,
    )
    assert [row["model"] for row in wrote] == ["ok"]
    assert written_payloads == [("ok", b"good")]
    stages = {row["model"]: row["stage"] for row in failed}
    assert stages == {
        "decode-fail": "decode",
        "encode-fail": "encode",
        "write-fail": "write",
    }


def test_catalog_refresh_failure_is_not_a_success() -> None:
    assert refresh_failed({"skipped": True, "reason": "no writes"}) is False
    assert refresh_failed({"skipped": True, "reason": "RECO_API_KEY is unset"}) is True
    assert refresh_failed({"skipped": False, "error": "timed out"}) is True
    assert refresh_failed({"status_code": 503, "body": {"ok": False}}) is True
    assert refresh_failed({"status_code": 200, "body": {"ok": True, "status": "ready"}}) is False
    assert refresh_failed({"status_code": 200, "body": {"ok": False, "error": "busy"}}) is True
