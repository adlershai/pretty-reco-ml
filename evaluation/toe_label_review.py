"""Focused toe-label review. Does not change labels or train.

Usage:
    python -m evaluation.toe_label_review

A shared numeric prefix is a review heuristic for possible color variants. It
does not mean those shoes have the same toe. Pair scores use one view per shoe,
main when that embedding exists, and are not a search over every pair of views.
Named cases are pinned for inspection. Similarity is not treated as a correction.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from data.config import LOCAL_ROOT
from evaluation.image_match import catalog_image_url
from evaluation.negative_review import VIEW_ORDER, ViewVector, latest_manifest, load_jsonl, normalize

STYLE_RE = re.compile(r"^(\d+)")
CHECK_MODELS = ("49201_A", "49201_B", "52026_005", "51517_005", "52199_002", "51517_004")
PENDING_MODELS = ("52026_005", "51517_005", "52199_002", "51517_004")
APPROVED_CHECKS = (
    {"model": "49201_B", "field": "toe_shape", "expected": "square", "source": "manual"},
    {"model": "43283_EM", "field": "sub_category", "expected": "Loafers", "also": ("category", "Loafers")},
)
PAIR_LIMIT = 40
OUT_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "toe_label_review"
CRITERIA = (
    "Round: the front edge is one continuous curve, with no corner and no flat section. "
    "Square: the front is blunt or has corners, including a soft square whose front is flat rather than curved. "
    "A soft square stays square. Do not relabel a round toe only because a similar shoe was marked square. "
    "Pointed: the toe continues to a tip or a narrow almond past the ball of the foot."
)
STYLE_GROUP_NOTE = (
    "A shared numeric prefix is only a review heuristic for possible color variants. "
    "It does not mean those shoes have the same toe."
)
SIMILARITY_NOTE = (
    "Each score uses one embedding per shoe: main when that view exists, otherwise pers, side, or det. "
    "This is not a search over every pair of views."
)


def style_code(model: str) -> str:
    match = STYLE_RE.match(str(model or "").strip())
    return match.group(1) if match else str(model or "").strip()


def _stored(row: dict[str, Any] | None, field: str) -> str | None:
    if row is None:
        return None
    value = row.get(field)
    if value is None:
        return None
    return str(value)


def confirmation_report(models: list[dict[str, Any]], sources: dict[str, str]) -> dict[str, Any]:
    """Compare the approved corrections with the labels in this manifest and the stored source."""
    by_model = {str(row.get("model") or ""): row for row in models}
    checks = []
    for spec in APPROVED_CHECKS:
        code = spec["model"]
        row = by_model.get(code)
        stored = _stored(row, spec["field"])
        expected_source = spec.get("source")
        stored_source = None if expected_source is None else str(sources.get(code) or "").strip().lower()
        ok = row is not None and stored == spec["expected"]
        if expected_source is not None:
            ok = ok and stored_source == expected_source
        also = spec.get("also")
        also_stored = None
        if also is not None:
            also_stored = _stored(row, also[0])
            ok = ok and also_stored == also[1]
        check = {
            "model": code,
            "ok": ok,
            "field": spec["field"],
            "expected": spec["expected"],
            "stored": stored,
        }
        if expected_source is not None:
            check["expected_source"] = expected_source
            check["stored_source"] = None if row is None else stored_source
        if also is not None:
            check["also_field"] = also[0]
            check["also_expected"] = also[1]
            check["also_stored"] = also_stored
        if not ok:
            check["discrepancy"] = _discrepancy(spec, row, stored, stored_source, also_stored)
        checks.append(check)
    pending = []
    for code in PENDING_MODELS:
        row = by_model.get(code)
        if row is None:
            pending.append({"model": code, "missing": True})
            continue
        pending.append(
            {
                "model": code,
                "toe_shape": row.get("toe_shape"),
                "sub_category": row.get("sub_category"),
                "category": row.get("category"),
                "split": row.get("split"),
            }
        )
    return {"checks": checks, "pending": pending}


def _discrepancy(
    spec: dict[str, Any],
    row: dict[str, Any] | None,
    stored: str | None,
    stored_source: str | None,
    also_stored: str | None,
) -> str:
    code = spec["model"]
    if row is None:
        return f"{code} is missing from this manifest."
    problems = []
    if stored != spec["expected"]:
        problems.append(f"{spec['field']} is {stored or 'blank'}, not {spec['expected']}")
    if spec.get("source") and stored_source != spec["source"]:
        problems.append(f"toe_shape_source is {stored_source or 'blank'}, not {spec['source']}")
    also = spec.get("also")
    if also is not None and also_stored != also[1]:
        problems.append(f"{also[0]} is {also_stored or 'blank'}, not {also[1]}")
    if not problems:
        problems.append("does not match the approved correction")
    return f"{code}: " + "; ".join(problems) + "."


def confirmation_note(report: dict[str, Any]) -> str:
    sentences = []
    for check in report["checks"]:
        if check["ok"]:
            sentence = f"{check['model']} {check['field']} is {check['stored']}"
            if check.get("expected_source"):
                sentence += f" and toe_shape_source is {check['stored_source']}"
            sentences.append(sentence + ".")
            continue
        sentences.append(f"Discrepancy: {check['discrepancy']}")
    pending_bits = []
    for row in report["pending"]:
        if row.get("missing"):
            pending_bits.append(f"{row['model']} is missing from this manifest")
        else:
            pending_bits.append(f"{row['model']} toe {row.get('toe_shape')}")
    if pending_bits:
        sentences.append("Still under review: " + ", ".join(pending_bits) + ".")
    return " ".join(sentences)


def verified_notes(report: dict[str, Any]) -> dict[str, str]:
    notes = {}
    for check in report["checks"]:
        if not check["ok"]:
            if check["stored"] is not None:
                notes[check["model"]] = "label discrepancy"
            continue
        if check.get("stored_source"):
            notes[check["model"]] = f"source {check['stored_source']}"
        else:
            notes[check["model"]] = f"stored {check['stored']}"
    return notes


def disagreeing_styles(models: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in models:
        if str(row.get("toe_shape") or "") not in {"round", "square", "pointed"}:
            continue
        grouped.setdefault(style_code(str(row.get("model") or "")), []).append(row)
    groups = []
    for rows in grouped.values():
        labels = {str(row.get("toe_shape")) for row in rows}
        if len(rows) > 1 and len(labels) > 1:
            groups.append(sorted(rows, key=lambda row: str(row.get("model"))))
    groups.sort(key=lambda rows: style_code(str(rows[0].get("model"))))
    return groups


def _primary_vector(
    model_id: int,
    views: list[str],
    embeddings: dict[tuple[int, str], ViewVector],
) -> tuple[str, np.ndarray] | None:
    present = set(views)
    for view in VIEW_ORDER:
        if view in present and (model_id, view) in embeddings:
            return view, embeddings[(model_id, view)].vector
    return None


def round_square_pairs(
    models: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], ViewVector],
    *,
    limit: int = PAIR_LIMIT,
) -> list[dict[str, Any]]:
    """Highest main-or-fallback cosine between a round model and a square model of another style."""
    rounds = []
    squares = []
    for row in models:
        toe = str(row.get("toe_shape") or "")
        if toe not in {"round", "square"}:
            continue
        found = _primary_vector(int(row["model_id"]), list(row.get("views") or []), embeddings)
        if found is None:
            continue
        view, vector = found
        item = {**row, "query_view": view, "vector": vector}
        (rounds if toe == "round" else squares).append(item)
    if not rounds or not squares:
        return []
    left = np.stack([item["vector"] for item in rounds])
    right = np.stack([item["vector"] for item in squares])
    scores = left @ right.T
    candidates = []
    for i, anchor in enumerate(rounds):
        for j, other in enumerate(squares):
            if style_code(str(anchor["model"])) == style_code(str(other["model"])):
                continue
            candidates.append((float(scores[i, j]), anchor, other))
    candidates.sort(key=lambda item: (-item[0], str(item[1]["model"]), str(item[2]["model"])))
    chosen = []
    for score, anchor, other in candidates[:limit]:
        chosen.append(
            {
                "score": round(score, 6),
                "round": _public_model(anchor),
                "square": _public_model(other),
                "round_view": anchor["query_view"],
                "square_view": other["query_view"],
            }
        )
    return chosen


def _public_model(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_id": int(row["model_id"]),
        "model": str(row.get("model") or ""),
        "category": row.get("category"),
        "sub_category": row.get("sub_category"),
        "toe_shape": row.get("toe_shape"),
        "split": row.get("split"),
        "views": list(row.get("views") or []),
    }


def image_url(model: str, view: str, embeddings: dict[tuple[int, str], ViewVector], model_id: int) -> str:
    item = embeddings.get((model_id, view))
    if item is not None:
        return item.url
    return catalog_image_url(model, view)


def render_html(
    *,
    confirmed_note: str,
    named: list[dict[str, Any]],
    groups: list[list[dict[str, Any]]],
    pairs: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], ViewVector],
    verified: dict[str, str] | None = None,
) -> str:
    def photos(row: dict[str, Any]) -> str:
        model_id = int(row["model_id"])
        code = str(row["model"])
        wanted = [view for view in ("main", "pers", "side", "det") if view in set(row.get("views") or [])]
        if not wanted:
            wanted = ["main"]
        tags = []
        for view in wanted:
            url = image_url(code, view, embeddings, model_id)
            tags.append(
                f'<figure><img src="{html.escape(url, quote=True)}" alt="{html.escape(code)} {view}">'
                f"<figcaption>{html.escape(view)}</figcaption></figure>"
            )
        return "".join(tags)

    def card(row: dict[str, Any], extra: str = "") -> str:
        note = (verified or {}).get(str(row.get("model") or ""), "")
        return (
            '<article class="card">'
            f"<h3>{html.escape(str(row.get('model')))}</h3>"
            f"<p>toe {html.escape(str(row.get('toe_shape') or ''))} · "
            f"{html.escape(str(row.get('sub_category') or ''))} · "
            f"split {html.escape(str(row.get('split') or ''))} {html.escape(note)} {extra}</p>"
            f'<div class="photos">{photos(row)}</div></article>'
        )

    group_html = []
    for rows in groups:
        code = style_code(str(rows[0].get("model")))
        labels = ", ".join(sorted({str(row.get("toe_shape")) for row in rows}))
        group_html.append(
            f"<section><h2>Style {html.escape(code)} · {html.escape(labels)}</h2>"
            f'<div class="row">{"".join(card(row) for row in rows)}</div></section>'
        )
    pair_html = []
    for pair in pairs:
        pair_html.append(
            "<section>"
            f"<h2>cosine {pair['score']:.3f}</h2>"
            '<div class="row">'
            f"{card(pair['round'], extra='compared on ' + pair['round_view'])}"
            f"{card(pair['square'], extra='compared on ' + pair['square_view'])}"
            "</div></section>"
        )
    named_html = "".join(card(row) for row in named)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Toe label review</title>
<style>
body {{ font-family: Georgia, serif; margin: 0; background: #f7f5f2; color: #1c1c1c; }}
header, section {{ padding: 16px 24px; }}
.criteria {{ background: #fff; }}
.row {{ display: flex; flex-wrap: wrap; gap: 16px; }}
.card {{ background: #fff; padding: 12px; width: min(100%, 420px); }}
.photos {{ display: flex; gap: 8px; flex-wrap: wrap; }}
img {{ width: 160px; height: 160px; object-fit: contain; background: #eee; }}
figure {{ margin: 0; }}
</style>
</head>
<body>
<header>
<h1>Toe label review</h1>
<p>{html.escape(confirmed_note)}</p>
</header>
<section class="criteria"><h2>Round versus soft square</h2><p>{html.escape(CRITERIA)}</p>
<p>Labels below are the current stored labels. A high cosine is not a correction.</p>
<p>{html.escape(STYLE_GROUP_NOTE)}</p>
<p>{html.escape(SIMILARITY_NOTE)}</p></section>
<section><h2>Named cases</h2><div class="row">{named_html}</div></section>
<h2 style="padding-left:24px">Same numeric prefix, different toe labels</h2>
<p style="padding-left:24px">{html.escape(STYLE_GROUP_NOTE)}</p>
{''.join(group_html)}
<h2 style="padding-left:24px">Similar round and square shoes from different prefixes</h2>
<p style="padding-left:24px">{html.escape(SIMILARITY_NOTE)}</p>
{''.join(pair_html)}
</body>
</html>
"""


def load_toe_sources() -> dict[str, str]:
    """Read the stored toe-shape source for every model. Unfiltered select is the allowed read."""
    from data.config import load_dotenv
    from data.db_client import DbApiClient

    load_dotenv()
    rows = DbApiClient().select("models", fields=["model", "toe_shape_source"], order_by="id ASC")
    return {str(row.get("model") or ""): str(row.get("toe_shape_source") or "") for row in rows}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the toe-label visual review")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--pairs", type=int, default=PAIR_LIMIT)
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    manifest_path = args.manifest or latest_manifest()
    models = load_jsonl(manifest_path)
    from embeddings.catalog_index import load_catalog_rows

    embeddings: dict[tuple[int, str], ViewVector] = {}
    for row in load_catalog_rows(refresh=False):
        if row.model_id is None:
            continue
        url = row.source_url or catalog_image_url(row.model, row.image_type)
        embeddings[(int(row.model_id), row.image_type)] = ViewVector(normalize(row.embedding), url)
    by_model = {str(row.get("model")): row for row in models}
    named = [by_model[code] for code in CHECK_MODELS if code in by_model]
    groups = disagreeing_styles(models)
    pairs = round_square_pairs(models, embeddings, limit=int(args.pairs))
    report = confirmation_report(models, load_toe_sources())
    note = confirmation_note(report)
    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "manifest": str(manifest_path),
        "criteria": CRITERIA,
        "style_grouping": STYLE_GROUP_NOTE,
        "similarity": SIMILARITY_NOTE,
        "confirmations": report["checks"],
        "pending_review": report["pending"],
        "named": [_public_model(row) for row in named],
        "style_groups": [[_public_model(row) for row in rows] for rows in groups],
        "round_square_pairs": pairs,
    }
    (args.out / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (args.out / "review.html").write_text(
        render_html(
            confirmed_note=note,
            named=named,
            groups=groups,
            pairs=pairs,
            embeddings=embeddings,
            verified=verified_notes(report),
        ),
        encoding="utf-8",
    )
    return {
        "out": str(args.out),
        "style_groups": len(groups),
        "pairs": len(pairs),
        "named": [row.get("model") for row in named],
    }


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(argv), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
