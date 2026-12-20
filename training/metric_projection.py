"""Train and evaluate independent category and toe-shape projections.

Usage:
    python -m training.metric_projection

Cycle 1 trains both projections on frozen SigLIP views from the latest
corrected manifest. Validation selects the checkpoint. Holdout is scored
only after both configurations are finalized.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn

from data.config import LOCAL_ROOT
from data.prepare_metric_catalog import HOLDOUT_PATH, load_held_out_ids
from embeddings.vision_encoder import EMBEDDING_DIMENSION, SIGLIP_MODEL_ID
from evaluation.negative_review import (
    CATEGORIES,
    HARD_COUNT,
    MODERATE_UNTIL,
    TOE_SHAPES,
    VIEW_ORDER,
    latest_manifest,
    load_jsonl,
    normalize,
)

SEED = 27
PROJECTIONS = ("sub_category", "toe_shape")
LABELS = {"sub_category": CATEGORIES, "toe_shape": TOE_SHAPES}
OUT_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "projections"
VALIDATION_PATH = HOLDOUT_PATH.with_name("metric_validation_ids.json")
HARD_WEIGHT = 0.60
MODERATE_WEIGHT = 0.30
RANDOM_WEIGHT = 0.10


@dataclass(frozen=True)
class TrainConfig:
    seed: int = SEED
    input_dim: int = EMBEDDING_DIMENSION
    output_dim: int = 128
    margin: float = 0.2
    learning_rate: float = 1e-3
    batch_size: int = 128
    max_epochs: int = 40
    patience: int = 6
    min_epochs: int = 8
    hard_weight: float = HARD_WEIGHT
    moderate_weight: float = MODERATE_WEIGHT
    random_weight: float = RANDOM_WEIGHT
    optimizer: str = "Adam"
    bias: bool = True


class LinearProjection(nn.Module):
    """One linear map, then L2 normalization."""

    def __init__(self, input_dim: int = EMBEDDING_DIMENSION, output_dim: int = 128, *, bias: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=bias)

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        projected = self.linear(vectors)
        return nn.functional.normalize(projected, p=2, dim=-1)


def cosine_triplet_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    positive_distance = 1.0 - (anchor * positive).sum(dim=-1)
    negative_distance = 1.0 - (anchor * negative).sum(dim=-1)
    return torch.relu(positive_distance - negative_distance + margin).mean()


def target_label(row: dict[str, Any], projection: str) -> str:
    return str(row["category"] if projection == "sub_category" else row.get("toe_shape") or "")


def eligible_views(row: dict[str, Any], embeddings: dict[tuple[int, str], np.ndarray]) -> list[str]:
    model_id = int(row["model_id"])
    listed = {str(view) for view in row.get("views") or []}
    return [view for view in VIEW_ORDER if view in listed and (model_id, view) in embeddings]


def projection_pool(
    manifest: Iterable[dict[str, Any]],
    embeddings: dict[tuple[int, str], np.ndarray],
    *,
    projection: str,
    allowed_ids: set[int] | None = None,
    blocked_ids: set[int] | None = None,
    required_split: str | None = "train",
) -> list[dict[str, Any]]:
    """Eligible models for one projection. Unknown target labels stay out."""
    labels = set(LABELS[projection])
    blocked = {int(model_id) for model_id in blocked_ids or ()}
    allowed = None if allowed_ids is None else {int(model_id) for model_id in allowed_ids}
    pool = []
    for row in manifest:
        model_id = int(row["model_id"])
        if allowed is not None and model_id not in allowed:
            continue
        if model_id in blocked:
            continue
        if required_split is not None and row.get("split") != required_split:
            continue
        if str(row.get("category") or "") in {"Girls", "Accessories"}:
            continue
        if target_label(row, projection) not in labels:
            continue
        if not eligible_views(row, embeddings):
            continue
        pool.append(row)
    return pool


def _model_scores(query: np.ndarray, model_views: dict[int, list[tuple[str, np.ndarray]]]) -> dict[int, tuple[float, str]]:
    scores: dict[int, tuple[float, str]] = {}
    for model_id, views in model_views.items():
        best: tuple[float, int, str] | None = None
        for index, (view, vector) in enumerate(views):
            score = float(query @ vector)
            if best is None or score > best[0] or (score == best[0] and index < best[1]):
                best = (score, index, view)
        if best is not None:
            scores[model_id] = (best[0], best[2])
    return scores


def _gallery_index(
    pool: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], np.ndarray],
) -> tuple[np.ndarray, list[int], list[str], dict[int, dict[str, Any]]]:
    vectors = []
    owners = []
    views = []
    by_id = {int(row["model_id"]): row for row in pool}
    for row in pool:
        model_id = int(row["model_id"])
        for view in eligible_views(row, embeddings):
            vectors.append(embeddings[(model_id, view)])
            owners.append(model_id)
            views.append(view)
    matrix = np.stack(vectors).astype(np.float32) if vectors else np.zeros((0, EMBEDDING_DIMENSION), dtype=np.float32)
    return matrix, owners, views, by_id


def _best_matches(query: np.ndarray, matrix: np.ndarray, owners: list[int], views: list[str]) -> dict[int, tuple[float, str]]:
    if matrix.size == 0:
        return {}
    scores = matrix @ query
    best: dict[int, tuple[float, str, int]] = {}
    for index, score in enumerate(scores.tolist()):
        model_id = owners[index]
        view = views[index]
        current = best.get(model_id)
        view_order = VIEW_ORDER.index(view)
        if current is None or score > current[0] or (score == current[0] and view_order < current[2]):
            best[model_id] = (float(score), view, view_order)
    return {model_id: (score, view) for model_id, (score, view, _) in best.items()}


def mine_negatives(
    pool: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], np.ndarray],
    *,
    projection: str,
) -> dict[tuple[int, str], dict[str, list[tuple[int, str]]]]:
    """Approved hard, moderate, and random bands for each training anchor view."""
    matrix, owners, views, by_id = _gallery_index(pool, embeddings)
    mined: dict[tuple[int, str], dict[str, list[tuple[int, str]]]] = {}
    for row in pool:
        anchor_id = int(row["model_id"])
        anchor_label = target_label(row, projection)
        for anchor_view in eligible_views(row, embeddings):
            matches = _best_matches(embeddings[(anchor_id, anchor_view)], matrix, owners, views)
            ranked = []
            for other_id, (score, view) in matches.items():
                other = by_id[other_id]
                if other_id == anchor_id or target_label(other, projection) == anchor_label:
                    continue
                ranked.append(
                    {
                        "model_id": other_id,
                        "view": view,
                        "score": score,
                        "same_category": str(other.get("category") or "") == str(row.get("category") or ""),
                    }
                )
            if projection == "toe_shape":
                ranked.sort(key=lambda item: (not item["same_category"], -item["score"], item["model_id"]))
            else:
                ranked.sort(key=lambda item: (-item["score"], item["model_id"]))
            mined[(anchor_id, anchor_view)] = {
                "hard": [(item["model_id"], item["view"]) for item in ranked[:HARD_COUNT]],
                "moderate": [(item["model_id"], item["view"]) for item in ranked[HARD_COUNT:MODERATE_UNTIL]],
                "random": [(item["model_id"], item["view"]) for item in ranked[MODERATE_UNTIL:]],
            }
    return mined


def sample_triplet(
    pool: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], np.ndarray],
    mined: dict[tuple[int, str], dict[str, list[tuple[int, str]]]],
    *,
    projection: str,
    rng: random.Random,
    config: TrainConfig,
) -> dict[str, Any]:
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pool:
        by_label[target_label(row, projection)].append(row)
    labels = [label for label in LABELS[projection] if by_label[label]]
    label = rng.choice(labels)
    anchor = rng.choice(sorted(by_label[label], key=lambda row: int(row["model_id"])))
    anchor_id = int(anchor["model_id"])
    anchor_view = rng.choice(eligible_views(anchor, embeddings))
    positives = [row for row in by_label[label] if int(row["model_id"]) != anchor_id]
    if not positives:
        raise RuntimeError(f"no positive for {anchor_id} in {label}")
    positive = rng.choice(sorted(positives, key=lambda row: int(row["model_id"])))
    positive_id = int(positive["model_id"])
    positive_view = rng.choice(eligible_views(positive, embeddings))
    bands = mined[(anchor_id, anchor_view)]
    weights = [
        ("hard", config.hard_weight),
        ("moderate", config.moderate_weight),
        ("random", config.random_weight),
    ]
    available = [(name, weight) for name, weight in weights if bands[name]]
    if not available:
        raise RuntimeError(f"no negative band for {anchor_id} {anchor_view}")
    total = sum(weight for _, weight in available)
    pick = rng.random() * total
    chosen = available[-1][0]
    cursor = 0.0
    for name, weight in available:
        cursor += weight
        if pick <= cursor:
            chosen = name
            break
    negative_id, negative_view = rng.choice(bands[chosen])
    return {
        "projection": projection,
        "label": label,
        "band": chosen,
        "anchor_id": anchor_id,
        "anchor_view": anchor_view,
        "positive_id": positive_id,
        "positive_view": positive_view,
        "negative_id": int(negative_id),
        "negative_view": str(negative_view),
        "anchor_label": target_label(anchor, projection),
        "positive_label": target_label(positive, projection),
        "negative_label": target_label(next(row for row in pool if int(row["model_id"]) == int(negative_id)), projection),
    }


def audit_triplet(
    triplet: dict[str, Any],
    *,
    train_ids: set[int],
    blocked_ids: set[int],
    manifest_views: dict[int, set[str]],
) -> None:
    ids = [triplet["anchor_id"], triplet["positive_id"], triplet["negative_id"]]
    if len(set(ids)) != 3:
        raise RuntimeError(f"triplet ids are not distinct: {ids}")
    if any(model_id not in train_ids for model_id in ids):
        raise RuntimeError(f"triplet left the training pool: {ids}")
    if set(ids) & blocked_ids:
        raise RuntimeError(f"reserved model in triplet: {sorted(set(ids) & blocked_ids)}")
    if triplet["positive_label"] != triplet["anchor_label"]:
        raise RuntimeError("positive does not share the anchor label")
    if triplet["negative_label"] == triplet["anchor_label"]:
        raise RuntimeError("negative shares the anchor label")
    for model_id, view in (
        (triplet["anchor_id"], triplet["anchor_view"]),
        (triplet["positive_id"], triplet["positive_view"]),
        (triplet["negative_id"], triplet["negative_view"]),
    ):
        if view not in manifest_views.get(int(model_id), set()):
            raise RuntimeError(f"view {view} is not approved for {model_id}")


def _stack(vectors: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.stack(vectors).astype(np.float32))


def train_projection(
    pool: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], np.ndarray],
    mined: dict[tuple[int, str], dict[str, list[tuple[int, str]]]],
    validation_rows: list[dict[str, Any]],
    *,
    projection: str,
    config: TrainConfig,
    blocked_ids: set[int],
) -> dict[str, Any]:
    rng = random.Random(config.seed + (0 if projection == "sub_category" else 1))
    torch.manual_seed(config.seed + (0 if projection == "sub_category" else 1))
    model = LinearProjection(config.input_dim, config.output_dim, bias=config.bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    train_ids = {int(row["model_id"]) for row in pool}
    manifest_views = {int(row["model_id"]): set(eligible_views(row, embeddings)) for row in pool}
    history = []
    best_score = -1.0
    best_state = None
    best_epoch = 0
    stale = 0
    steps = max(1, len(pool))
    started = time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        losses = []
        for _ in range(0, steps, config.batch_size):
            batch = min(config.batch_size, steps - len(losses) * config.batch_size)
            anchors = []
            positives = []
            negatives = []
            for _step in range(batch):
                triplet = sample_triplet(pool, embeddings, mined, projection=projection, rng=rng, config=config)
                audit_triplet(triplet, train_ids=train_ids, blocked_ids=blocked_ids, manifest_views=manifest_views)
                anchors.append(embeddings[(triplet["anchor_id"], triplet["anchor_view"])])
                positives.append(embeddings[(triplet["positive_id"], triplet["positive_view"])])
                negatives.append(embeddings[(triplet["negative_id"], triplet["negative_view"])])
            optimizer.zero_grad()
            loss = cosine_triplet_loss(
                model(_stack(anchors)),
                model(_stack(positives)),
                model(_stack(negatives)),
                config.margin,
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        projected = project_embeddings(model, embeddings)
        metrics = evaluate_split(validation_rows, pool, projected, projection=projection)
        score = float(metrics["model_balanced"]["balanced_top1"])
        history.append({"epoch": epoch, "loss": round(sum(losses) / len(losses), 6), "validation_balanced_top1": score})
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch >= config.min_epochs and stale >= config.patience:
            break
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    return {
        "model": model,
        "best_epoch": best_epoch,
        "best_validation_balanced_top1": best_score,
        "epochs_ran": len(history),
        "history": history,
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }


def project_embeddings(model: LinearProjection, embeddings: dict[tuple[int, str], np.ndarray]) -> dict[tuple[int, str], np.ndarray]:
    model.eval()
    keys = list(embeddings)
    with torch.no_grad():
        projected = model(_stack([embeddings[key] for key in keys])).cpu().numpy()
    return {key: projected[index] for index, key in enumerate(keys)}


def _rank_models(
    query: np.ndarray,
    gallery: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], np.ndarray],
) -> list[tuple[int, float]]:
    matrix, owners, views, _ = _gallery_index(gallery, embeddings)
    matches = _best_matches(query, matrix, owners, views)
    ranked = [(model_id, score) for model_id, (score, _view) in matches.items()]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked


def evaluate_split(
    queries: list[dict[str, Any]],
    gallery: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], np.ndarray],
    *,
    projection: str,
) -> dict[str, Any]:
    labels = LABELS[projection]
    gallery_by_id = {int(row["model_id"]): row for row in gallery}
    matrix, owners, views, _ = _gallery_index(gallery, embeddings)
    view_rows = []
    for row in queries:
        truth = target_label(row, projection)
        model_id = int(row["model_id"])
        for view in eligible_views(row, embeddings):
            matches = _best_matches(embeddings[(model_id, view)], matrix, owners, views)
            ranked = sorted(((other_id, score) for other_id, (score, _view) in matches.items()), key=lambda item: (-item[1], item[0]))
            top_ids = [item[0] for item in ranked[:5]]
            predicted = target_label(gallery_by_id[top_ids[0]], projection) if top_ids else ""
            top5 = [target_label(gallery_by_id[item], projection) for item in top_ids]
            view_rows.append(
                {
                    "model_id": model_id,
                    "view": view,
                    "truth": truth,
                    "predicted": predicted,
                    "top1": predicted == truth,
                    "top5": truth in top5,
                }
            )
    return summarize_predictions(view_rows, labels)


def summarize_predictions(view_rows: list[dict[str, Any]], labels: tuple[str, ...]) -> dict[str, Any]:
    def rates(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"count": 0, "top1": None, "top5": None, "balanced_top1": None, "per_class": {}}
        per_class = {}
        recalls = []
        for label in labels:
            chosen = [row for row in rows if row["truth"] == label]
            correct = sum(1 for row in chosen if row["top1"])
            accuracy = None if not chosen else correct / len(chosen)
            per_class[label] = {"count": len(chosen), "correct": correct, "accuracy": accuracy}
            if chosen:
                recalls.append(accuracy)
        return {
            "count": len(rows),
            "top1": sum(1 for row in rows if row["top1"]) / len(rows),
            "top5": sum(1 for row in rows if row["top5"]) / len(rows),
            "balanced_top1": None if not recalls else sum(recalls) / len(recalls),
            "per_class": per_class,
        }

    by_model: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in view_rows:
        by_model[int(row["model_id"])].append(row)
    model_rows = []
    for model_id, rows in by_model.items():
        model_rows.append(
            {
                "model_id": model_id,
                "truth": rows[0]["truth"],
                "predicted": Counter(row["predicted"] for row in rows).most_common(1)[0][0],
                "top1": sum(1 for row in rows if row["top1"]) / len(rows) >= 0.5,
                "top5": sum(1 for row in rows if row["top5"]) / len(rows) >= 0.5,
                "top1_rate": sum(1 for row in rows if row["top1"]) / len(rows),
                "top5_rate": sum(1 for row in rows if row["top5"]) / len(rows),
            }
        )
    # Model-balanced rates use the mean of each model's view rates, then the same summaries.
    model_view_rows = []
    for row in model_rows:
        model_view_rows.append(
            {
                "model_id": row["model_id"],
                "view": "model",
                "truth": row["truth"],
                "predicted": row["predicted"],
                "top1": row["top1_rate"],
                "top5": row["top5_rate"],
            }
        )
    model_balanced = _rates_from_scores(model_view_rows, labels)
    by_view = {}
    for view in VIEW_ORDER:
        chosen = [row for row in view_rows if row["view"] == view]
        if chosen:
            by_view[view] = rates(chosen)
    confusion = {truth: {predicted: 0 for predicted in labels} for truth in labels}
    for row in view_rows:
        if row["truth"] in confusion and row["predicted"] in confusion[row["truth"]]:
            confusion[row["truth"]][row["predicted"]] += 1
    return {
        "view": rates(view_rows),
        "model_balanced": model_balanced,
        "by_view": by_view,
        "confusion": confusion,
        "query_models": len(by_model),
        "query_views": len(view_rows),
    }


def _rates_from_scores(rows: list[dict[str, Any]], labels: tuple[str, ...]) -> dict[str, Any]:
    if not rows:
        return {"count": 0, "top1": None, "top5": None, "balanced_top1": None, "per_class": {}}
    per_class = {}
    recalls = []
    for label in labels:
        chosen = [row for row in rows if row["truth"] == label]
        accuracy = None if not chosen else sum(float(row["top1"]) for row in chosen) / len(chosen)
        per_class[label] = {"count": len(chosen), "accuracy": accuracy}
        if chosen:
            recalls.append(accuracy)
    return {
        "count": len(rows),
        "top1": sum(float(row["top1"]) for row in rows) / len(rows),
        "top5": sum(float(row["top5"]) for row in rows) / len(rows),
        "balanced_top1": None if not recalls else sum(recalls) / len(recalls),
        "per_class": per_class,
    }


def pair_separation(
    rows: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], np.ndarray],
    *,
    projection: str,
) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: int(row["model_id"]))
    same = []
    different = []
    coverage = Counter()
    for left_index, left in enumerate(ordered):
        for right in ordered[left_index + 1 :]:
            score = _pair_score(left, right, embeddings)
            if score is None:
                continue
            left_label = target_label(left, projection)
            right_label = target_label(right, projection)
            if left_label == right_label:
                same.append(score)
                coverage[left_label] += 1
            else:
                different.append(score)
    same_mean = None if not same else float(np.mean(same))
    different_mean = None if not different else float(np.mean(different))
    return {
        "pair_rule": "maximum cosine across the two models' approved views",
        "same_label_pairs": len(same),
        "different_label_pairs": len(different),
        "same_label_mean": same_mean,
        "different_label_mean": different_mean,
        "separation": None if same_mean is None or different_mean is None else same_mean - different_mean,
        "same_label_class_coverage": dict(coverage),
    }


def _pair_score(left: dict[str, Any], right: dict[str, Any], embeddings: dict[tuple[int, str], np.ndarray]) -> float | None:
    best = None
    for left_view in eligible_views(left, embeddings):
        for right_view in eligible_views(right, embeddings):
            score = float(embeddings[(int(left["model_id"]), left_view)] @ embeddings[(int(right["model_id"]), right_view)])
            if best is None or score > best:
                best = score
    return best


def load_embeddings() -> dict[tuple[int, str], np.ndarray]:
    from embeddings.catalog_index import load_catalog_rows

    embeddings = {}
    for row in load_catalog_rows(refresh=False):
        if row.model_id is None or row.image_type not in VIEW_ORDER:
            continue
        embeddings[(int(row.model_id), str(row.image_type))] = normalize(row.embedding)
    return embeddings


def split_counts(manifest: list[dict[str, Any]], validation_ids: set[int], holdout_ids: set[int]) -> dict[str, Any]:
    by_id = {int(row["model_id"]): row for row in manifest}
    def eligible(ids: set[int], projection: str) -> int:
        count = 0
        for model_id in ids:
            row = by_id.get(int(model_id))
            if row is None:
                continue
            if str(row.get("category") or "") in {"Girls", "Accessories"}:
                continue
            if target_label(row, projection) not in LABELS[projection]:
                continue
            if not list(row.get("views") or []):
                continue
            count += 1
        return count
    return {
        "reserved_validation": len(validation_ids),
        "reserved_holdout": len(holdout_ids),
        "eligible_validation": {projection: eligible(validation_ids, projection) for projection in PROJECTIONS},
        "eligible_holdout": {projection: eligible(holdout_ids, projection) for projection in PROJECTIONS},
    }


def targets_met(category: dict[str, Any], toe: dict[str, Any]) -> dict[str, Any]:
    category_score = category["projected"]["model_balanced"]["balanced_top1"]
    toe_score = toe["projected"]["model_balanced"]["balanced_top1"]
    category_base = category["baseline"]["model_balanced"]["balanced_top1"]
    toe_base = toe["baseline"]["model_balanced"]["balanced_top1"]
    category_sep = category["projected_pairs"]["separation"]
    toe_sep = toe["projected_pairs"]["separation"]
    category_base_sep = category["baseline_pairs"]["separation"]
    toe_base_sep = toe["baseline_pairs"]["separation"]
    checks = {
        "category_balanced_top1": category_score is not None and category_score >= 0.90,
        "toe_balanced_top1": toe_score is not None and toe_score >= 0.85,
        "category_beats_siglip": category_score is not None and category_base is not None and category_score > category_base,
        "toe_beats_siglip": toe_score is not None and toe_base is not None and toe_score > toe_base,
        "category_separation": category_sep is not None and category_base_sep is not None and category_sep > category_base_sep,
        "toe_separation": toe_sep is not None and toe_base_sep is not None and toe_sep > toe_base_sep,
    }
    return {"met": all(checks.values()), "checks": checks}


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Projection cycle 1",
        "",
        f"Manifest `{payload['manifest_version']}`. Seed {payload['config']['seed']}.",
        f"Reserved validation {payload['splits']['reserved_validation']}, holdout {payload['splits']['reserved_holdout']}.",
        "",
    ]
    for projection in PROJECTIONS:
        block = payload["projections"][projection]
        base = block["baseline"]["model_balanced"]
        proj = block["projected"]["model_balanced"]
        lines.extend(
            [
                f"## {projection}",
                "",
                f"Training models {block['training_models']}. Validation models {block['validation_models']}.",
                f"Best epoch {block['best_epoch']} of {block['epochs_ran']}. Runtime {block['runtime_seconds']}s.",
                f"SigLIP model-balanced Top-1 {base['top1']:.3f}, balanced Top-1 {base['balanced_top1']:.3f}.",
                f"Projected model-balanced Top-1 {proj['top1']:.3f}, balanced Top-1 {proj['balanced_top1']:.3f}.",
                f"Separation SigLIP {block['baseline_pairs']['separation']:.3f}, projected {block['projected_pairs']['separation']:.3f}.",
                "",
            ]
        )
    decision = payload["decision"]
    lines.append("## Decision")
    lines.append("")
    if decision["met"]:
        lines.append("Validation targets were met. Holdout results are in the machine-readable report.")
    else:
        lines.append("Validation targets were not all met. Cycle 2 waits for approval of one adjustment.")
        failed = [name for name, ok in decision["checks"].items() if not ok]
        lines.append("Missed checks: " + ", ".join(failed) + ".")
    lines.append("")
    return "\n".join(lines)


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    config = TrainConfig(seed=int(args.seed))
    manifest_path = args.manifest or latest_manifest()
    manifest = load_jsonl(manifest_path)
    validation_ids = load_held_out_ids(args.validation_file)
    holdout_ids = load_held_out_ids(args.holdout_file)
    blocked = validation_ids | holdout_ids
    embeddings = load_embeddings()
    splits = split_counts(manifest, validation_ids, holdout_ids)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for projection in PROJECTIONS:
        pool = projection_pool(
            manifest,
            embeddings,
            projection=projection,
            blocked_ids=blocked,
            required_split="train",
        )
        validation_rows = projection_pool(
            manifest,
            embeddings,
            projection=projection,
            allowed_ids=validation_ids,
            required_split=None,
        )
        print(f"mining {projection} negatives for {len(pool)} training models", flush=True)
        mined = mine_negatives(pool, embeddings, projection=projection)
        print(f"training {projection}", flush=True)
        trained = train_projection(
            pool,
            embeddings,
            mined,
            validation_rows,
            projection=projection,
            config=config,
            blocked_ids=blocked,
        )
        projected = project_embeddings(trained["model"], embeddings)
        baseline = evaluate_split(validation_rows, pool, embeddings, projection=projection)
        projected_metrics = evaluate_split(validation_rows, pool, projected, projection=projection)
        weight_path = out_dir / f"{projection}_cycle1.pt"
        torch.save(
            {
                "projection": projection,
                "config": asdict(config),
                "state_dict": trained["model"].state_dict(),
                "embedding_model": SIGLIP_MODEL_ID,
                "manifest": str(manifest_path),
            },
            weight_path,
        )
        results[projection] = {
            "training_models": len(pool),
            "validation_models": len(validation_rows),
            "best_epoch": trained["best_epoch"],
            "epochs_ran": trained["epochs_ran"],
            "runtime_seconds": trained["runtime_seconds"],
            "history": trained["history"],
            "weights": str(weight_path),
            "baseline": baseline,
            "projected": projected_metrics,
            "baseline_pairs": pair_separation(validation_rows, embeddings, projection=projection),
            "projected_pairs": pair_separation(validation_rows, projected, projection=projection),
        }
    decision = targets_met(results["sub_category"], results["toe_shape"])
    holdout = None
    if decision["met"] and args.holdout:
        holdout = {}
        for projection in PROJECTIONS:
            pool = projection_pool(manifest, embeddings, projection=projection, blocked_ids=blocked, required_split="train")
            holdout_rows = projection_pool(
                manifest,
                embeddings,
                projection=projection,
                allowed_ids=holdout_ids,
                required_split=None,
            )
            checkpoint = torch.load(out_dir / f"{projection}_cycle1.pt", map_location="cpu", weights_only=False)
            model = LinearProjection(config.input_dim, config.output_dim, bias=config.bias)
            model.load_state_dict(checkpoint["state_dict"])
            projected = project_embeddings(model, embeddings)
            holdout[projection] = {
                "models": len(holdout_rows),
                "baseline": evaluate_split(holdout_rows, pool, embeddings, projection=projection),
                "projected": evaluate_split(holdout_rows, pool, projected, projection=projection),
            }
    version = manifest_path.parent.name.split("-", 1)[-1]
    payload = {
        "cycle": 1,
        "manifest": str(manifest_path),
        "manifest_version": version,
        "embedding_model": SIGLIP_MODEL_ID,
        "config": asdict(config),
        "splits": splits,
        "validation_ids": sorted(validation_ids),
        "holdout_ids": sorted(holdout_ids),
        "projections": results,
        "decision": decision,
        "holdout": holdout,
    }
    (out_dir / "cycle1.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "cycle1.md").write_text(render_report(payload), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train category and toe-shape projections")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--validation-file", type=Path, default=VALIDATION_PATH)
    parser.add_argument("--holdout-file", type=Path, default=HOLDOUT_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR / "cycle1")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--holdout", action="store_true", help="Score the holdout only after validation targets are met")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    payload = run(argv)
    summary = {
        "manifest_version": payload["manifest_version"],
        "decision": payload["decision"],
        "splits": payload["splits"],
        "projections": {
            name: {
                "training_models": block["training_models"],
                "validation_models": block["validation_models"],
                "best_epoch": block["best_epoch"],
                "runtime_seconds": block["runtime_seconds"],
                "baseline_balanced_top1": block["baseline"]["model_balanced"]["balanced_top1"],
                "projected_balanced_top1": block["projected"]["model_balanced"]["balanced_top1"],
                "baseline_separation": block["baseline_pairs"]["separation"],
                "projected_separation": block["projected_pairs"]["separation"],
            }
            for name, block in payload["projections"].items()
        },
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
