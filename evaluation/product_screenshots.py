"""Capture mobile product-page screenshots for ready evaluation queries.

Usage:
    python -m evaluation.product_screenshots

Only https pages on prettyballerinas.co.il are opened. Playwright is imported
when the command runs. A failed page is recorded and left without an image.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from data.config import LOCAL_ROOT
from evaluation.recognition_dataset import canonical_shop_url

DEFAULT_QUERIES = LOCAL_ROOT / "outputs" / "recognition_eval" / "dataset" / "queries.jsonl"
MOBILE_USER_AGENT = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture mobile shop screenshots for the evaluation dataset")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def capture_queries(
    queries: list[dict[str, Any]],
    out_dir: Path,
    fetch: Callable[[str], bytes],
) -> list[dict[str, Any]]:
    """Fill image_path for ready screenshot queries. Other rows are copied through."""
    out_dir.mkdir(parents=True, exist_ok=True)
    updated = []
    shots = 0
    for query in queries:
        if query.get("source") != "screenshot" or query.get("image_path") or query.get("unavailable_reason"):
            updated.append(query)
            continue
        page = canonical_shop_url(query.get("page_url"))
        copied = dict(query)
        if not page:
            copied["unavailable_reason"] = "off_site"
            copied["counts_as_identity"] = False
            updated.append(copied)
            continue
        dest = out_dir / f"{str(query.get('query_id') or 'screenshot').replace(':', '_')}.jpg"
        try:
            dest.write_bytes(fetch(page))
        except Exception as exc:
            copied["unavailable_reason"] = "screenshot_failed"
            copied["error"] = str(exc)
            copied["counts_as_identity"] = False
            updated.append(copied)
            continue
        copied["image_path"] = str(dest)
        copied["page_url"] = page
        updated.append(copied)
        shots += 1
        if shots % 25 == 0:
            print(f"screenshots {shots}", flush=True)
    return updated


def capture_with_playwright(queries: list[dict[str, Any]], out_dir: Path) -> list[dict[str, Any]]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise SystemExit(
            "Playwright is not installed. Install it in the evaluation environment "
            "with: pip install playwright && playwright install chromium"
        ) from exc
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(
            viewport={"width": 390, "height": 844},
            device_scale_factor=2,
            is_mobile=True,
            has_touch=True,
            user_agent=MOBILE_USER_AGENT,
        )
        page = context.new_page()

        def fetch(url: str) -> bytes:
            page.goto(url, wait_until="domcontentloaded", timeout=45000)
            return page.screenshot(type="jpeg", quality=80)

        try:
            return capture_queries(queries, out_dir, fetch)
        finally:
            context.close()
            browser.close()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    queries = load_jsonl(args.queries)
    out_dir = args.out or (args.queries.parent / "screenshots")
    updated = capture_with_playwright(queries, out_dir)
    write_jsonl(args.queries, updated)
    ready = sum(1 for row in updated if row.get("source") == "screenshot" and row.get("image_path"))
    failed = sum(1 for row in updated if row.get("source") == "screenshot" and row.get("unavailable_reason"))
    print(json.dumps({"screenshots": ready, "unavailable": failed, "queries": str(args.queries)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
