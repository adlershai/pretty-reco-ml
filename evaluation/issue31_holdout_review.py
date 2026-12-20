"""Holdout screenshot visual review for issue 31.

Usage:
    python -m evaluation.issue31_holdout_review

Uses the existing A and D holdout results. Does not rescore.
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path
from typing import Any

from data.config import LOCAL_ROOT
from evaluation.image_match import catalog_image_url
from evaluation.negative_review import load_jsonl

OUT_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "issue31"
SCREENSHOT_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "dataset" / "screenshots"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write the issue 31 holdout screenshot review table")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    return parser.parse_args(argv)


def rank_class(rank: Any) -> str:
    try:
        value = int(rank)
    except (TypeError, ValueError):
        return "miss"
    return "hit" if 1 <= value <= 10 else "miss"


def rank_text(rank: Any) -> str:
    if rank is None or rank == "":
        return "none"
    return str(rank)


def result_cell(row: dict[str, Any]) -> str:
    rank = row.get("rank")
    rank_html = f'<p class="rank {rank_class(rank)}">correct model rank {html.escape(rank_text(rank))}</p>'
    if not row.get("candidate_count"):
        return f"<p>No candidates</p>{rank_html}"
    top = (row.get("candidates") or [{}])[0]
    model = str(top.get("model") or "")
    view = str(top.get("image_type") or "main")
    image = catalog_image_url(model, view) if model else ""
    fallback = catalog_image_url(model, "main") if model else ""
    image_html = (
        f'<img src="{html.escape(image)}" alt="{html.escape(model)}" '
        f'onerror="this.onerror=null;this.src=\'{html.escape(fallback)}\'">'
        if image
        else ""
    )
    return f"{image_html}<p>{html.escape(model)}</p>{rank_html}"


def screenshot_src(query: dict[str, Any], html_dir: Path) -> str:
    path = Path(str(query.get("image_path") or ""))
    if not path.is_file():
        path = SCREENSHOT_DIR / f"screenshot_{query.get('model_id')}.jpg"
    try:
        return path.resolve().relative_to(html_dir.resolve()).as_posix()
    except ValueError:
        return Path("..", "dataset", "screenshots", path.name).as_posix()


def render_html(
    queries: list[dict[str, Any]],
    results_a: dict[str, dict[str, Any]],
    results_d: dict[str, dict[str, Any]],
    html_dir: Path,
) -> str:
    rows = []
    for query in queries:
        query_id = str(query["query_id"])
        model = str(query.get("model") or "")
        screenshot = screenshot_src(query, html_dir)
        catalog = catalog_image_url(model, "main")
        rows.append(
            "<tr>"
            f'<td><img src="{html.escape(screenshot)}" alt="{html.escape(query_id)}"></td>'
            "<td>"
            f'<img src="{html.escape(catalog)}" alt="{html.escape(model)}">'
            f"<p>{html.escape(model)}</p>"
            f"<p>{html.escape(str(query.get('category') or ''))}</p>"
            f"<p>{html.escape(str(query.get('toe_shape') or ''))}</p>"
            "</td>"
            f"<td>{result_cell(results_a[query_id])}</td>"
            f"<td>{result_cell(results_d[query_id])}</td>"
            "</tr>"
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Issue 31 holdout screenshot review</title>
<style>
body {{ font-family: Georgia, serif; margin: 16px; color: #1c1c1c; background: #f7f5f2; }}
table {{ border-collapse: collapse; width: 100%; background: #fff; }}
th, td {{ border: 1px solid #ccc; padding: 12px; vertical-align: top; width: 25%; }}
th {{ background: #eee; text-align: left; }}
img {{ width: 280px; height: 280px; object-fit: contain; background: #f0f0f0; display: block; }}
p {{ margin: 8px 0 0; }}
.rank {{ font-weight: bold; }}
.hit {{ color: #0a7a28; }}
.miss {{ color: #b00020; }}
</style>
</head>
<body>
<h1>Issue 31 holdout screenshot review</h1>
<p>75 holdout shop screenshots. Existing A and D results. Rank is green inside Top-10 and red otherwise.</p>
<table>
<thead>
<tr><th>Image</th><th>Our data</th><th>A result</th><th>D result</th></tr>
</thead>
<tbody>
{''.join(rows)}
</tbody>
</table>
</body>
</html>
"""


def run(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    queries = load_jsonl(args.out / "holdout_queries.jsonl")
    results_a = {str(row["query_id"]): row for row in load_jsonl(args.out / "holdout_A.jsonl")}
    results_d = {str(row["query_id"]): row for row in load_jsonl(args.out / "holdout_D.jsonl")}
    if len(queries) != 75 or set(results_a) != {str(row["query_id"]) for row in queries} or set(results_d) != set(results_a):
        raise RuntimeError("holdout review requires the existing 75 A and D results")
    path = args.out / "holdout_review.html"
    path.write_text(render_html(queries, results_a, results_d, args.out), encoding="utf-8")
    print(path)
    return path


def main(argv: list[str] | None = None) -> int:
    run(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
