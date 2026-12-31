"""Stamp the V2 watermark on new 1024 packshots. Existing V1 files are left alone.

Usage:
    python -m watermark_v2.stamp_packshots --dir PATH
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from data.config import load_dotenv
from data.db_client import DbApiClient
from embeddings.catalog_index import MODEL_CODES_PROC
from embeddings.stamp_packshots import model_code_from_name
from embeddings.watermark import already_stamped
from watermark_v2.config import CYCLE1, MAX_ID
from watermark_v2.detect import decode, make_codebook
from watermark_v2.embed import embed

JPEG_QUALITY = 95
# Filename spelling to the exact DB model code. No other alias conversion.
LEGACY_FILENAME_CODES = {
    "35663_I": "35663.I",
    "35663_OV": "35663.OV",
    "35663_MH": "35663.MH",
    "35663_PO": "35663.PO",
    "35663_OU": "35663.OU",
    "35663_OT": "35663.OT",
    "40724_R": "40724.R",
}


def registry_ids(client: DbApiClient | None = None) -> dict[str, int]:
    """Model ids from get_reco_model_codes, independent of the embedding catalog."""
    load_dotenv()
    db = client or DbApiClient()
    ids: dict[str, int] = {}
    for row in db.proc(MODEL_CODES_PROC, {}):
        code = str(row.get("model") or "").strip()
        try:
            model_id = int(row.get("id"))
        except (TypeError, ValueError):
            continue
        if code:
            ids[code] = model_id
    return ids


def resolve_model_id(filename_code: str, ids: dict[str, int]) -> int | None:
    db_code = LEGACY_FILENAME_CODES.get(filename_code, filename_code)
    return ids.get(db_code)


def stamp_file(path: Path, ids: dict[str, int], book) -> str:
    code = model_code_from_name(path.name)
    if not code:
        return "skip"
    model_id = resolve_model_id(code, ids)
    if model_id is None:
        return "unresolved"
    if not 0 <= model_id <= MAX_ID:
        return "out_of_range"
    image = Image.open(path).convert("RGB")
    if image.size != (1024, 1024):
        return "skip"
    if already_stamped(image, code):
        return "already_v1"
    if decode(image, book, CYCLE1).present:
        return "already"
    embed(image, model_id, CYCLE1).save(path, format="JPEG", quality=JPEG_QUALITY, subsampling=0)
    return "stamped"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stamp the V2 packshot watermark")
    parser.add_argument("--dir", type=Path)
    parser.add_argument("--file", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    paths = list(args.file)
    if args.dir is not None:
        paths.extend(sorted(p for p in args.dir.iterdir() if p.is_file()))
    if not paths:
        raise SystemExit("stamp requires --dir or --file")
    ids = registry_ids()
    book = make_codebook(ids.values(), CYCLE1)
    counts: dict[str, int] = {}
    for path in paths:
        result = stamp_file(path, ids, book)
        counts[result] = counts.get(result, 0) + 1
        print(f"{result:12} {path.name}", flush=True)
    print("watermark v2 " + " ".join(f"{k} {v}" for k, v in sorted(counts.items())), flush=True)


if __name__ == "__main__":
    main()
