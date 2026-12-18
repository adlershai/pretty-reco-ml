"""Visual review of metric-learning negatives. Does not train.

Usage:
    python -m evaluation.negative_review

Uses the refreshed catalog manifest and the cached frozen SigLIP rows.
Anchors and negatives come from the training partition only. Validation ids
and the pinned holdout are excluded. Sampling is deterministic for a seed.
"""

from __future__ import annotations

import argparse
import html
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from data.config import LOCAL_ROOT
from data.prepare_metric_catalog import HOLDOUT_PATH, load_held_out_ids
from evaluation.image_match import catalog_image_url

SEED = 22
VIEW_ORDER = ("main", "pers", "side", "det")
CATEGORIES = ("Ballerinas", "Boots", "Heels", "Loafers", "Sandals", "Shoes")
TOE_SHAPES = ("pointed", "round", "square")
PROJECTIONS = ("sub_category", "toe_shape")
ANCHORS_PER_CATEGORY = 2
ANCHORS_PER_TOE = 4
HARD_COUNT = 20
MODERATE_COUNT = 20
MODERATE_UNTIL = 100
RANDOM_COUNT = 10
MANIFEST_ROOT = LOCAL_ROOT / "outputs" / "recognition_eval" / "manifests"
OUT_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "negative_review"
VALIDATION_PATH = HOLDOUT_PATH.with_name("metric_validation_ids.json")


@dataclass(frozen=True)
class ViewVector:
    vector: np.ndarray
    url: str


@dataclass(frozen=True)
class Negative:
    band: str
    rank: int
    similarity_rank: int
    model_id: int
    model: str
    category: str
    sub_category: str
    toe_shape: str
    view: str
    score: float
    image_url: str
    same_category: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "band": self.band,
            "rank": self.rank,
            "similarity_rank": self.similarity_rank,
            "model_id": self.model_id,
            "model": self.model,
            "category": self.category,
            "sub_category": self.sub_category,
            "toe_shape": self.toe_shape,
            "view": self.view,
            "score": round(self.score, 6),
            "image_url": self.image_url,
            "same_category": self.same_category,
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
    same_category_pool: int
    negatives: list[Negative] = field(default_factory=list)
    shortages: dict[str, int] = field(default_factory=dict)
    fallback_other_category: dict[str, int] = field(default_factory=dict)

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
            "same_category_pool": self.same_category_pool,
            "shortages": self.shortages,
            "fallback_other_category": self.fallback_other_category,
            "negatives": [item.to_dict() for item in self.negatives],
        }


def latest_manifest(root: Path = MANIFEST_ROOT) -> Path:
    versions = sorted(path for path in root.iterdir() if (path / "manifest.jsonl").is_file())
    if not versions:
        raise FileNotFoundError(f"no manifest under {root}")
    return versions[-1] / "manifest.jsonl"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("embedding norm is zero")
    return array / norm


def training_pool(
    manifest: Iterable[dict[str, Any]],
    *,
    validation_ids: set[int],
    holdout_ids: set[int],
) -> list[dict[str, Any]]:
    """Train-split models whose ids are in neither reserved set."""
    blocked = {int(model_id) for model_id in validation_ids} | {int(model_id) for model_id in holdout_ids}
    pool = []
    for row in manifest:
        model_id = int(row["model_id"])
        if row.get("split") != "train" or model_id in blocked:
            continue
        category = str(row.get("category") or "")
        toe = str(row.get("toe_shape") or "")
        if category not in CATEGORIES or toe not in TOE_SHAPES:
            continue
        if not list(row.get("views") or []):
            continue
        pool.append(row)
    return pool


def choose_view(
    model_id: int,
    views: Iterable[str],
    embeddings: dict[tuple[int, str], ViewVector],
) -> str | None:
    present = set(views)
    for view in VIEW_ORDER:
        if view in present and (model_id, view) in embeddings:
            return view
    return None


def _best_view(
    query: np.ndarray,
    model_id: int,
    embeddings: dict[tuple[int, str], ViewVector],
) -> tuple[str, float, str] | None:
    best: tuple[float, int, str, str] | None = None
    for index, view in enumerate(VIEW_ORDER):
        item = embeddings.get((model_id, view))
        if item is None:
            continue
        score = float(query @ item.vector)
        if best is None or score > best[0] or (score == best[0] and index < best[1]):
            best = (score, index, view, item.url)
    if best is None:
        return None
    return best[2], best[0], best[3]


def rank_negatives(
    anchor: dict[str, Any],
    anchor_view: str,
    pool: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], ViewVector],
    *,
    projection: str,
) -> list[dict[str, Any]]:
    """Eligible other models, best view against the anchor view."""
    query = embeddings[(int(anchor["model_id"]), anchor_view)].vector
    target = str(anchor["category"] if projection == "sub_category" else anchor["toe_shape"])
    ranked = []
    for row in pool:
        model_id = int(row["model_id"])
        if model_id == int(anchor["model_id"]):
            continue
        label = str(row["category"] if projection == "sub_category" else row["toe_shape"])
        if label == target:
            continue
        match = _best_view(query, model_id, embeddings)
        if match is None:
            continue
        view, score, url = match
        ranked.append(
            {
                "model_id": model_id,
                "model": str(row["model"]),
                "category": str(row["category"]),
                "sub_category": str(row.get("sub_category") or ""),
                "toe_shape": str(row["toe_shape"]),
                "view": view,
                "score": score,
                "image_url": url,
                "same_category": str(row["category"]) == str(anchor["category"]),
            }
        )
    if projection == "toe_shape":
        ranked.sort(key=lambda item: (not item["same_category"], -item["score"], item["model_id"]))
    else:
        ranked.sort(key=lambda item: (-item["score"], item["model_id"]))
    similarity_order = sorted(range(len(ranked)), key=lambda index: (-ranked[index]["score"], ranked[index]["model_id"]))
    similarity_rank = {ranked[index]["model_id"]: place for place, index in enumerate(similarity_order, start=1)}
    for place, item in enumerate(ranked, start=1):
        item["rank"] = place
        item["similarity_rank"] = similarity_rank[item["model_id"]]
    return ranked


def _take_band(ranked: list[dict[str, Any]], start: int, end: int | None, count: int, rng: random.Random, band: str) -> tuple[list[Negative], int]:
    window = ranked[start:] if end is None else ranked[start:end]
    if band == "hard":
        chosen = window[:count]
    else:
        chosen = rng.sample(window, min(count, len(window))) if window else []
        chosen.sort(key=lambda item: item["rank"])
    shortage = max(0, count - len(chosen))
    negatives = [
        Negative(
            band=band,
            rank=int(item["rank"]),
            similarity_rank=int(item["similarity_rank"]),
            model_id=int(item["model_id"]),
            model=item["model"],
            category=item["category"],
            sub_category=item["sub_category"],
            toe_shape=item["toe_shape"],
            view=item["view"],
            score=float(item["score"]),
            image_url=item["image_url"],
            same_category=bool(item["same_category"]),
        )
        for item in chosen
    ]
    return negatives, shortage


def review_anchor(
    anchor: dict[str, Any],
    anchor_view: str,
    pool: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], ViewVector],
    *,
    projection: str,
    rng: random.Random,
) -> AnchorReview:
    ranked = rank_negatives(anchor, anchor_view, pool, embeddings, projection=projection)
    hard, hard_short = _take_band(ranked, 0, HARD_COUNT, HARD_COUNT, rng, "hard")
    moderate, moderate_short = _take_band(ranked, HARD_COUNT, MODERATE_UNTIL, MODERATE_COUNT, rng, "moderate")
    random_rows, random_short = _take_band(ranked, MODERATE_UNTIL, None, RANDOM_COUNT, rng, "random")
    negatives = hard + moderate + random_rows
    seen = [item.model_id for item in negatives]
    if len(seen) != len(set(seen)):
        raise RuntimeError(f"duplicate negative for {anchor['model']}")
    fallback = {
        band: sum(1 for item in negatives if item.band == band and not item.same_category)
        for band in ("hard", "moderate", "random")
    }
    if projection != "toe_shape":
        fallback = {band: 0 for band in fallback}
    return AnchorReview(
        projection=projection,
        model_id=int(anchor["model_id"]),
        model=str(anchor["model"]),
        view=anchor_view,
        category=str(anchor["category"]),
        sub_category=str(anchor.get("sub_category") or ""),
        toe_shape=str(anchor["toe_shape"]),
        image_url=embeddings[(int(anchor["model_id"]), anchor_view)].url,
        pool_size=len(ranked),
        same_category_pool=sum(1 for item in ranked if item["same_category"]),
        negatives=negatives,
        shortages={"hard": hard_short, "moderate": moderate_short, "random": random_short},
        fallback_other_category=fallback,
    )


def select_anchors(
    pool: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], ViewVector],
    rng: random.Random,
) -> tuple[list[tuple[str, dict[str, Any], str]], list[dict[str, Any]]]:
    """Return (projection, model, view) anchors and shortage notes."""
    usable = []
    for row in pool:
        view = choose_view(int(row["model_id"]), row.get("views") or [], embeddings)
        if view is not None:
            usable.append((row, view))
    notes = []
    selected: list[tuple[str, dict[str, Any], str]] = []

    def pick(projection: str, label: str, wanted: int, rows: list[tuple[dict[str, Any], str]]) -> None:
        ordered = sorted(rows, key=lambda item: int(item[0]["model_id"]))
        take = min(wanted, len(ordered))
        if take < wanted:
            notes.append({"projection": projection, "label": label, "available": len(ordered), "requested": wanted})
        if take == 0:
            return
        for row, view in rng.sample(ordered, take):
            selected.append((projection, row, view))

    by_category: dict[str, list[tuple[dict[str, Any], str]]] = {name: [] for name in CATEGORIES}
    by_toe: dict[str, list[tuple[dict[str, Any], str]]] = {name: [] for name in TOE_SHAPES}
    for row, view in usable:
        by_category[str(row["category"])].append((row, view))
        by_toe[str(row["toe_shape"])].append((row, view))
    for category in CATEGORIES:
        pick("sub_category", category, ANCHORS_PER_CATEGORY, by_category[category])
    for toe in TOE_SHAPES:
        pick("toe_shape", toe, ANCHORS_PER_TOE, by_toe[toe])
    return selected, notes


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


def missing_embeddings(
    pool: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], ViewVector],
) -> list[dict[str, Any]]:
    missing = []
    for row in pool:
        model_id = int(row["model_id"])
        for view in row.get("views") or []:
            if (model_id, str(view)) not in embeddings:
                missing.append({"model_id": model_id, "model": row.get("model"), "view": view})
    return missing


def audit(reviews: list[AnchorReview], blocked: set[int]) -> None:
    for review in reviews:
        if review.model_id in blocked:
            raise RuntimeError(f"anchor {review.model_id} is reserved")
        ids = [item.model_id for item in review.negatives]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"duplicate negatives for anchor {review.model_id}")
        leaked = sorted(set(ids) & blocked)
        if leaked:
            raise RuntimeError(f"reserved models in negatives: {leaked[:5]}")
        if review.model_id in ids:
            raise RuntimeError(f"anchor {review.model_id} is its own negative")


def render_html(reviews: list[AnchorReview], summary: dict[str, Any]) -> str:
    def tile(item: Negative, *, mark_fallback: bool) -> str:
        rank = f"rank {item.rank}"
        if item.similarity_rank != item.rank:
            rank += f" · similarity rank {item.similarity_rank}"
        badge = ""
        if mark_fallback and not item.same_category:
            badge = '<span class="badge">other category</span>'
        return (
            "<figure>"
            f'<img src="{html.escape(item.image_url, quote=True)}" alt="{html.escape(item.model)}">'
            f"<figcaption><strong>{html.escape(item.model)}</strong> {badge}<br>"
            f"{html.escape(item.sub_category)} · {html.escape(item.category)} · {html.escape(item.toe_shape)}<br>"
            f"view {html.escape(item.view)} · cosine {item.score:.3f}<br>{html.escape(rank)}</figcaption></figure>"
        )

    panels = []
    options: dict[str, list[str]] = {name: [] for name in PROJECTIONS}
    for review in reviews:
        key = f"{review.projection}:{review.model_id}"
        label = f"{review.model} · {review.category} · {review.toe_shape} · {review.view}"
        options[review.projection].append(f'<option value="{html.escape(key, quote=True)}">{html.escape(label)}</option>')
        groups = {band: [item for item in review.negatives if item.band == band] for band in ("hard", "moderate", "random")}
        titles = {
            "hard": f"Hard · top {HARD_COUNT}",
            "moderate": f"Moderate · {MODERATE_COUNT} from ranks {HARD_COUNT + 1}–{MODERATE_UNTIL}",
            "random": f"Random · {RANDOM_COUNT} outside the top {MODERATE_UNTIL}",
        }
        sections = []
        for band in ("hard", "moderate", "random"):
            short = review.shortages.get(band, 0)
            note = f" · short {short}" if short else ""
            fallback = review.fallback_other_category.get(band, 0)
            if review.projection == "toe_shape" and fallback:
                note += f" · {fallback} from another category"
            sections.append(
                f"<section><h3>{titles[band]}{html.escape(note)}</h3>"
                f'<div class="grid">{"".join(tile(item, mark_fallback=review.projection == "toe_shape") for item in groups[band])}</div></section>'
            )
        panels.append(
            f'<article class="panel" data-projection="{review.projection}" data-anchor="{html.escape(key, quote=True)}" hidden>'
            '<div class="anchor">'
            f'<img src="{html.escape(review.image_url, quote=True)}" alt="{html.escape(review.model)}">'
            "<div><h2>"
            f"{html.escape(review.model)}</h2>"
            f"<p>sub-category {html.escape(review.sub_category)} · category {html.escape(review.category)}"
            f" · toe {html.escape(review.toe_shape)} · view {html.escape(review.view)}</p>"
            f"<p>eligible negatives {review.pool_size} · same category {review.same_category_pool}</p></div></div>"
            f"{''.join(sections)}</article>"
        )
    tabs = []
    for projection, title in (("sub_category", "Sub-category"), ("toe_shape", "Toe shape")):
        tabs.append(
            f'<section class="tab" data-tab="{projection}">'
            f'<label>{title} <select data-projection="{projection}">{"".join(options[projection])}</select></label>'
            "</section>"
        )
    coverage = html.escape(json.dumps(summary["coverage"], ensure_ascii=False))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Negative sampling review</title>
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
.badge {{ background: #f3e2c4; padding: 0 4px; }}
h3 {{ margin-top: 24px; }}
</style>
</head>
<body>
<header>
<h1>Negative sampling review</h1>
<p>Training models only. Seed {summary["seed"]}. Anchors {summary["anchor_count"]}. Negatives {summary["negative_count"]}. Missing catalog views {summary["missing_view_count"]}.</p>
<p data-coverage="{coverage}">Validation excluded {summary["excluded_validation"]}. Holdout excluded {summary["excluded_held_out"]}.</p>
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
    parser = argparse.ArgumentParser(description="Build the negative-sampling visual review")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--holdout-file", type=Path, default=HOLDOUT_PATH)
    parser.add_argument("--validation-file", type=Path, default=VALIDATION_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args(argv)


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
    audit(reviews, blocked)
    missing = missing_embeddings(pool, embeddings)
    summary = {
        "seed": int(args.seed),
        "manifest": str(manifest_path),
        "anchor_count": len(reviews),
        "negative_count": sum(len(review.negatives) for review in reviews),
        "excluded_validation": len(validation_ids),
        "excluded_held_out": len(holdout_ids),
        "training_models": len(pool),
        "missing_view_count": len(missing),
        "anchor_shortages": anchor_shortages,
        "coverage": {
            "by_category": {name: sum(1 for row in pool if row["category"] == name) for name in CATEGORIES},
            "by_toe_shape": {name: sum(1 for row in pool if row["toe_shape"] == name) for name in TOE_SHAPES},
        },
    }
    payload = {
        **summary,
        "sampling": {
            "hard": f"top {HARD_COUNT}",
            "moderate": f"{MODERATE_COUNT} seeded models from ranks {HARD_COUNT + 1}-{MODERATE_UNTIL}",
            "random": f"{RANDOM_COUNT} seeded models outside the top {MODERATE_UNTIL}",
            "toe_shape_order": "same category first, then cosine, then model id",
            "anchor_view": "main, then pers, side, det",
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
