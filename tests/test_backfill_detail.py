"""Detail backfill URL order. No downloads and no encoder."""

from embeddings.backfill_detail import detail_urls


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
