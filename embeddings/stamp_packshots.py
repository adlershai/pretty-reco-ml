"""Stamp hidden model codes onto local packshot JPGs before WebP conversion.

Usage:
    python -m embeddings.stamp_packshots --dir PATH
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from embeddings.watermark import already_stamped, hide_code

SKIP_MARKERS = ("_onfeet", "_inspiration", "_back", "_top")
VIEW_SUFFIXES = ("_side", "_det", "_pers")
JPEG_QUALITY = 95


def model_code_from_name(filename: str) -> str | None:
    path = Path(filename)
    if path.suffix.lower() not in {".jpg", ".jpeg"}:
        return None
    stem = path.stem
    lowered = stem.lower()
    if any(marker in lowered for marker in SKIP_MARKERS):
        return None
    for suffix in VIEW_SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def stamp_file(path: Path) -> str:
    model = model_code_from_name(path.name)
    if not model:
        return "skip"
    image = Image.open(path).convert("RGB")
    if already_stamped(image, model):
        return "already"
    stamped = hide_code(image, model)
    stamped.save(path, format="JPEG", quality=JPEG_QUALITY, subsampling=0)
    return "stamped"


def stamp_paths(paths: list[Path]) -> dict[str, int]:
    counts = {"stamped": 0, "already": 0, "skip": 0}
    for path in paths:
        result = stamp_file(path)
        counts[result] = counts.get(result, 0) + 1
        print(f"{result:8} {path.name}", flush=True)
    return counts


def stamp_directory(directory: Path) -> dict[str, int]:
    files = sorted(path for path in directory.iterdir() if path.is_file())
    return stamp_paths(files)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stamp hidden packshot model codes")
    parser.add_argument("--dir", type=Path)
    parser.add_argument("--file", type=Path, action="append", default=[])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.file:
        missing = [path for path in args.file if not path.is_file()]
        if missing:
            raise SystemExit(f"packshot file not found: {missing[0]}")
        counts = stamp_paths(list(args.file))
    elif args.dir is not None:
        if not args.dir.is_dir():
            raise SystemExit(f"packshot folder not found: {args.dir}")
        counts = stamp_directory(args.dir)
    else:
        raise SystemExit("stamp requires --dir or --file")
    print(
        f"watermark stamped {counts['stamped']} already {counts['already']} skip {counts['skip']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
