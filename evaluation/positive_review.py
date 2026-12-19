"""Visual review of random positive sampling. Does not train.

Usage:
    python -m evaluation.positive_review

Training models only. Validation ids and the pinned holdout are excluded.
Each anchor draws 10 other models that share its projection label. The view
is a random manifest view that has a frozen embedding. Cosine is recorded
after the draw and does not affect selection. Seed 26 is fixed.
"""

from __future__ import annotations

import argparse
import html
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from data.config import LOCAL_ROOT
from data.prepare_metric_catalog import HOLDOUT_PATH, load_held_out_ids
from evaluation.image_match import catalog_image_url
from evaluation.negative_review import (
    CATEGORIES,
    PROJECTIONS,
    TOE_SHAPES,
    VIEW_ORDER,
    ViewVector,
    latest_manifest,
    load_jsonl,
    missing_embeddings,
    normalize,
    training_pool,
)
from evaluation.toe_label_review import style_code

SEED = 26
ANCHORS_PER_CATEGORY = 2
ANCHORS_PER_TOE = 4
POSITIVE_COUNT = 10
OUT_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "positive_review"
VALIDATION_PATH = HOLDOUT_PATH.with_name("metric_validation_ids.json")


@dataclass(frozen=True)
class Positive:
    model_id: int
    model: str
    category: str
    sub_category: str
    toe_shape: str
    view: str
    score: float
    image_url: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model": self.model,
            "category": self.category,
            "sub_category": self.sub_category,
            "toe_shape": self.toe_shape,
            "view": self.view,
            "score": round(self.score, 6),
            "image_url": self.image_url,
        }


@dataclass
class AnchorReview:
    projection: str
    model_id: int
    model: str
    view: str
    category: str
    sub_category: str
    toe_shape: str
    image_url: str
    pool_size: int
    positives: list[Positive] = field(default_factory=list)
    shortage: int = 0
    repeated_styles: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "projection": self.projection,
            "model_id": self.model_id,
            "model": self.model,
            "view": self.view,
            "category": self.category,
            "sub_category": self.sub_category,
            "toe_shape": self.toe_shape,
            "image_url": self.image_url,
            "pool_size": self.pool_size,
            "shortage": self.shortage,
            "repeated_styles": self.repeated_styles,
            "positives": [item.to_dict() for item in self.positives],
        }


def manifest_version(path: Path) -> str:
    name = path.parent.name
    return name.split("-", 1)[1] if "-" in name else name


def eligible_views(row: dict[str, Any], embeddings: dict[tuple[int, str], ViewVector]) -> list[str]:
    model_id = int(row["model_id"])
    listed = {str(view) for view in row.get("views") or []}
    return [view for view in VIEW_ORDER if view in listed and (model_id, view) in embeddings]


def target_label(row: dict[str, Any], projection: str) -> str:
    return str(row["category"] if projection == "sub_category" else row["toe_shape"])


def _sample_view(row: dict[str, Any], embeddings: dict[tuple[int, str], ViewVector], rng: random.Random) -> str:
    return rng.choice(eligible_views(row, embeddings))


def select_anchors(
    pool: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], ViewVector],
    rng: random.Random,
) -> tuple[list[tuple[str, dict[str, Any], str]], list[dict[str, Any]]]:
    usable = [row for row in pool if eligible_views(row, embeddings)]
    notes: list[dict[str, Any]] = []
    selected: list[tuple[str, dict[str, Any], str]] = []

    def pick(projection: str, label: str, wanted: int, rows: list[dict[str, Any]]) -> None:
        ordered = sorted(rows, key=lambda row: int(row["model_id"]))
        take = min(wanted, len(ordered))
        if take < wanted:
            notes.append({"projection": projection, "label": label, "available": len(ordered), "requested": wanted})
        if take == 0:
            return
        for row in rng.sample(ordered, take):
            selected.append((projection, row, _sample_view(row, embeddings, rng)))

    by_category: dict[str, list[dict[str, Any]]] = {name: [] for name in CATEGORIES}
    by_toe: dict[str, list[dict[str, Any]]] = {name: [] for name in TOE_SHAPES}
    for row in usable:
        by_category[str(row["category"])].append(row)
        by_toe[str(row["toe_shape"])].append(row)
    for category in CATEGORIES:
        pick("sub_category", category, ANCHORS_PER_CATEGORY, by_category[category])
    for toe in TOE_SHAPES:
        pick("toe_shape", toe, ANCHORS_PER_TOE, by_toe[toe])
    return selected, notes


def repeated_styles(anchor_model: str, positives: list[Positive]) -> list[dict[str, Any]]:
    grouped: dict[str, list[str]] = {}
    for code in [anchor_model, *[item.model for item in positives]]:
        grouped.setdefault(style_code(code), []).append(code)
    repeats = []
    for style, models in sorted(grouped.items()):
        unique = list(dict.fromkeys(models))
        if len(unique) > 1:
            repeats.append({"style": style, "models": unique})
    return repeats


def review_anchor(
    anchor: dict[str, Any],
    view: str,
    pool: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], ViewVector],
    *,
    projection: str,
    rng: random.Random,
) -> AnchorReview:
    label = target_label(anchor, projection)
    anchor_id = int(anchor["model_id"])
    eligible = [
        row
        for row in pool
        if int(row["model_id"]) != anchor_id and target_label(row, projection) == label and eligible_views(row, embeddings)
    ]
    eligible.sort(key=lambda row: int(row["model_id"]))
    take = min(POSITIVE_COUNT, len(eligible))
    chosen = rng.sample(eligible, take) if take else []
    anchor_vector = embeddings[(anchor_id, view)].vector
    positives = []
    for row in chosen:
        positive_view = _sample_view(row, embeddings, rng)
        item = embeddings[(int(row["model_id"]), positive_view)]
        positives.append(
            Positive(
                model_id=int(row["model_id"]),
                model=str(row.get("model") or ""),
                category=str(row.get("category") or ""),
                sub_category=str(row.get("sub_category") or ""),
                toe_shape=str(row.get("toe_shape") or ""),
                view=positive_view,
                score=float(anchor_vector @ item.vector),
                image_url=item.url,
            )
        )
    return AnchorReview(
        projection=projection,
        model_id=anchor_id,
        model=str(anchor.get("model") or ""),
        view=view,
        category=str(anchor.get("category") or ""),
        sub_category=str(anchor.get("sub_category") or ""),
        toe_shape=str(anchor.get("toe_shape") or ""),
        image_url=embeddings[(anchor_id, view)].url,
        pool_size=len(eligible),
        positives=positives,
        shortage=POSITIVE_COUNT - take,
        repeated_styles=repeated_styles(str(anchor.get("model") or ""), positives),
    )


def build_review(
    pool: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], ViewVector],
    *,
    seed: int = SEED,
) -> tuple[list[AnchorReview], list[dict[str, Any]]]:
    rng = random.Random(seed)
    selected, notes = select_anchors(pool, embeddings, rng)
    reviews = [
        review_anchor(row, view, pool, embeddings, projection=projection, rng=rng)
        for projection, row, view in selected
    ]
    return reviews, notes


def audit(reviews: list[AnchorReview], blocked: set[int], manifest_views: dict[int, set[str]]) -> None:
    for review in reviews:
        if review.model_id in blocked:
            raise RuntimeError(f"anchor {review.model_id} is reserved")
        if review.view not in manifest_views.get(review.model_id, set()):
            raise RuntimeError(f"anchor {review.model_id} view {review.view} is not in the manifest")
        ids = [item.model_id for item in review.positives]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"duplicate positives for anchor {review.model_id}")
        if review.model_id in ids:
            raise RuntimeError(f"anchor {review.model_id} is its own positive")
        leaked = sorted(set(ids) & blocked)
        if leaked:
            raise RuntimeError(f"reserved models in positives: {leaked[:5]}")
        for item in review.positives:
            if item.view not in manifest_views.get(item.model_id, set()):
                raise RuntimeError(f"positive {item.model_id} view {item.view} is not in the manifest")
            if review.projection == "sub_category" and item.category != review.category:
                raise RuntimeError(f"positive {item.model_id} is not category {review.category}")
            if review.projection == "toe_shape" and item.toe_shape != review.toe_shape:
                raise RuntimeError(f"positive {item.model_id} is not toe {review.toe_shape}")


def render_html(reviews: list[AnchorReview], summary: dict[str, Any]) -> str:
    def tile(item: Positive) -> str:
        return (
            "<figure>"
            f'<img src="{html.escape(item.image_url, quote=True)}" alt="{html.escape(item.model)}">'
            f"<figcaption><strong>{html.escape(item.model)}</strong><br>"
            f"{html.escape(item.sub_category)} · {html.escape(item.category)} · {html.escape(item.toe_shape)}<br>"
            f"view {html.escape(item.view)} · cosine {item.score:.3f}</figcaption></figure>"
        )

    panels = []
    options: dict[str, list[str]] = {name: [] for name in PROJECTIONS}
    for review in reviews:
        key = f"{review.projection}:{review.model_id}"
        label = f"{review.model} · {review.category} · {review.toe_shape} · {review.view}"
        options[review.projection].append(
            f'<option value="{html.escape(key, quote=True)}">{html.escape(label)}</option>'
        )
        short = f" · short {review.shortage}" if review.shortage else ""
        styles = ""
        if review.repeated_styles:
            shown = ", ".join(
                f"{group['style']} ({', '.join(group['models'])})" for group in review.repeated_styles
            )
            styles = f"<p>Repeated base designs, for inspection: {html.escape(shown)}</p>"
        panels.append(
            f'<article class="panel" data-projection="{review.projection}" data-anchor="{html.escape(key, quote=True)}" hidden>'
            '<div class="anchor">'
            f'<img src="{html.escape(review.image_url, quote=True)}" alt="{html.escape(review.model)}">'
            "<div><h2>"
            f"{html.escape(review.model)}</h2>"
            f"<p>sub-category {html.escape(review.sub_category)} · category {html.escape(review.category)}"
            f" · toe {html.escape(review.toe_shape)} · view {html.escape(review.view)}</p>"
            f"<p>eligible positives {review.pool_size}</p>{styles}</div></div>"
            f"<section><h3>Random positives · {POSITIVE_COUNT}{html.escape(short)}</h3>"
            f'<div class="grid">{"".join(tile(item) for item in review.positives)}</div></section></article>'
        )
    tabs = []
    for projection, title in (("sub_category", "Sub-category"), ("toe_shape", "Toe shape")):
        tabs.append(
            f'<section class="tab" data-tab="{projection}">'
            f'<label>{title} <select data-projection="{projection}">{"".join(options[projection])}</select></label>'
            "</section>"
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Positive sampling review</title>
<style>
body {{ font-family: Georgia, serif; margin: 0; color: #1c1c1c; background: #f7f5f2; }}
header, .tabs {{ padding: 16px 24px; background: #fff; }}
.tabs button {{ margin-right: 8px; }}
.panel {{ padding: 0 24px 32px; }}
.anchor {{ position: sticky; top: 0; display: flex; gap: 16px; background: #fff; padding: 12px 0; z-index: 2; border-bottom: 1px solid #ddd; }}
.anchor img, figure img {{ width: 180px; height: 180px; object-fit: contain; background: #eee; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 12px; }}
figure {{ margin: 0; background: #fff; padding: 8px; }}
figcaption {{ font-size: 13px; line-height: 1.35; }}
h3 {{ margin-top: 24px; }}
</style>
</head>
<body>
<header>
<h1>Positive sampling review</h1>
<p>Training models only. Seed {summary["seed"]}. Anchors {summary["anchor_count"]}. Positives {summary["positive_count"]}. Missing catalog views {summary["missing_view_count"]}.</p>
<p>Cosine is the frozen SigLIP score of the two selected views. It was not used to choose the models.</p>
<p>Validation excluded {summary["excluded_validation"]}. Holdout excluded {summary["excluded_held_out"]}.</p>
</header>
<div class="tabs">
<button type="button" data-show="sub_category">Sub-category</button>
<button type="button" data-show="toe_shape">Toe shape</button>
{''.join(tabs)}
</div>
{''.join(panels)}
<script>
const tabs = document.querySelectorAll("[data-show]");
const panels = document.querySelectorAll(".panel");
function show(projection) {{
  document.querySelectorAll(".tab").forEach((node) => {{
    node.hidden = node.dataset.tab !== projection;
  }});
  const select = document.querySelector(`select[data-projection="${{projection}}"]`);
  const anchor = select.value;
  panels.forEach((panel) => {{
    panel.hidden = panel.dataset.anchor !== anchor;
  }});
}}
tabs.forEach((button) => button.addEventListener("click", () => show(button.dataset.show)));
document.querySelectorAll("select").forEach((select) => {{
  select.addEventListener("change", () => show(select.dataset.projection));
}});
show("sub_category");
</script>
</body>
</html>
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the random-positive visual review")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--holdout-file", type=Path, default=HOLDOUT_PATH)
    parser.add_argument("--validation-file", type=Path, default=VALIDATION_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args(argv)


def _coverage(reviews: list[AnchorReview], pool: list[dict[str, Any]]) -> dict[str, Any]:
    anchor_views: dict[str, int] = {view: 0 for view in VIEW_ORDER}
    positive_views: dict[str, int] = {view: 0 for view in VIEW_ORDER}
    for review in reviews:
        anchor_views[review.view] = anchor_views.get(review.view, 0) + 1
        for item in review.positives:
            positive_views[item.view] = positive_views.get(item.view, 0) + 1
    return {
        "by_category": {name: sum(1 for row in pool if row["category"] == name) for name in CATEGORIES},
        "by_toe_shape": {name: sum(1 for row in pool if row["toe_shape"] == name) for name in TOE_SHAPES},
        "anchor_views": anchor_views,
        "positive_views": positive_views,
        "anchors_by_category": {
            name: sum(1 for review in reviews if review.projection == "sub_category" and review.category == name)
            for name in CATEGORIES
        },
        "anchors_by_toe": {
            name: sum(1 for review in reviews if review.projection == "toe_shape" and review.toe_shape == name)
            for name in TOE_SHAPES
        },
    }


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    manifest_path = args.manifest or latest_manifest()
    manifest = load_jsonl(manifest_path)
    validation_ids = load_held_out_ids(args.validation_file)
    holdout_ids = load_held_out_ids(args.holdout_file)
    pool = training_pool(manifest, validation_ids=validation_ids, holdout_ids=holdout_ids)
    from embeddings.catalog_index import load_catalog_rows

    embeddings: dict[tuple[int, str], ViewVector] = {}
    for row in load_catalog_rows(refresh=False):
        if row.model_id is None:
            continue
        url = row.source_url or catalog_image_url(row.model, row.image_type)
        embeddings[(int(row.model_id), row.image_type)] = ViewVector(normalize(row.embedding), url)
    reviews, anchor_shortages = build_review(pool, embeddings, seed=int(args.seed))
    blocked = {int(model_id) for model_id in validation_ids} | {int(model_id) for model_id in holdout_ids}
    manifest_views = {int(row["model_id"]): {str(view) for view in row.get("views") or []} for row in manifest}
    audit(reviews, blocked, manifest_views)
    missing = missing_embeddings(pool, embeddings)
    positive_shortages = [
        {"model_id": review.model_id, "model": review.model, "projection": review.projection, "shortage": review.shortage}
        for review in reviews
        if review.shortage
    ]
    summary = {
        "seed": int(args.seed),
        "manifest": str(manifest_path),
        "manifest_version": manifest_version(manifest_path),
        "anchor_count": len(reviews),
        "positive_count": sum(len(review.positives) for review in reviews),
        "excluded_validation": len(validation_ids),
        "excluded_held_out": len(holdout_ids),
        "training_models": len(pool),
        "missing_view_count": len(missing),
        "anchor_shortages": anchor_shortages,
        "positive_shortages": positive_shortages,
        "repeated_style_anchors": sum(1 for review in reviews if review.repeated_styles),
        "coverage": _coverage(reviews, pool),
    }
    payload = {
        **summary,
        "sampling": {
            "positives": f"{POSITIVE_COUNT} random models sharing the projection label",
            "views": "one random manifest view with a stored embedding",
            "cosine": "frozen SigLIP score of the selected views, after selection",
        },
        "missing_views": missing,
        "anchors": [review.to_dict() for review in reviews],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (args.out / "review.html").write_text(render_html(reviews, summary), encoding="utf-8")
    summary["out"] = str(args.out)
    return summary


def main(argv: list[str] | None = None) -> int:
    summary = run(argv)
    print(json.dumps({key: summary[key] for key in summary if key != "coverage"}, indent=2))
    print(json.dumps(summary["coverage"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
