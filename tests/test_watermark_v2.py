"""Experimental V2 watermark (issue 37)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from evaluation.issue37_degrade import offset, partial_top, publish, shot
from watermark_v2.coding import payload_bits, payload_valid
from watermark_v2.config import CYCLE1
from watermark_v2.detect import decode, make_codebook
from watermark_v2.embed import embed
from watermark_v2.identify import V2Identifier

CATALOG = {f"M{i}": i for i in range(1, 600)}


@pytest.fixture(scope="module")
def book():
    return make_codebook(CATALOG.values())


def _canvas(color=(233, 224, 225)):
    return Image.new("RGB", (1024, 1024), color)


def test_payload_crc_detects_errors():
    bits = payload_bits(2985)
    assert payload_valid(bits) == 2985
    bits[3] ^= 1
    assert payload_valid(bits) is None


def test_copies_sit_at_the_specified_positions():
    (x0, y0), (x1, y1) = CYCLE1.origins()
    assert x0 == 50 and y0 + CYCLE1.side // 2 == 250
    assert x1 + CYCLE1.side == 974 and y1 + CYCLE1.side // 2 == 774


@pytest.mark.parametrize("color", [(233, 224, 225), (255, 255, 255), (0, 0, 0), (200, 40, 40)])
def test_round_trip_on_different_backgrounds(book, color):
    read = decode(publish(embed(_canvas(color), 321)), book)
    assert read.accepted and read.model_id == 321


def test_mark_stays_faint_on_flat_canvas():
    delta = np.asarray(embed(_canvas(), 42), dtype=int) - np.asarray(_canvas(), dtype=int)
    assert np.abs(delta).max() <= 2


def test_offset_and_partial_crop(book):
    marked = publish(embed(_canvas(), 77))
    for degrade in (offset, partial_top):
        assert decode(degrade(marked), book).model_id == 77


def test_unmarked_and_disagreeing_copies_are_rejected(book):
    assert not decode(_canvas(), book).accepted
    read = decode(shot(publish(embed(_canvas(), 10, second_id=20))), book)
    assert not read.accepted and read.reason == "copies_disagree"


def test_out_of_range_ids_are_left_out_of_the_codebook():
    book = make_codebook([1, 2, 20000])
    assert list(book.ids) == [1, 2]


def test_identifier_flow():
    ident = V2Identifier(CATALOG)
    calls = []

    def fallback(image):
        calls.append(image)
        return [{"model": "M5"}, {"model": "M6"}]

    marked = embed(_canvas(), 100)
    hit = ident.identify(marked, {"M100"}, fallback)
    assert hit["status"] == "match" and hit["match"]["model_id"] == 100 and not calls

    offline = ident.identify(marked, {"M5"}, fallback)
    assert offline["watermark"]["reason"] == "model_offline"
    assert offline["candidates"] == [{"model": "M5"}]

    missing = ident.identify(_canvas(), {"M9"}, fallback)
    assert missing["status"] == "uncertain" and len(calls) == 2
