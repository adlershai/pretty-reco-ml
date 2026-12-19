"""Projection normalization, triplet integrity, and evaluation aggregation."""

from __future__ import annotations

import random

import numpy as np
import torch

from training.metric_projection import (
    LinearProjection,
    TrainConfig,
    audit_triplet,
    cosine_triplet_loss,
    mine_negatives,
    projection_pool,
    sample_triplet,
    summarize_predictions,
)


def _vector(index: int) -> np.ndarray:
    array = np.zeros(4, dtype=np.float32)
    array[index % 4] = 1.0
    return array


def _row(model_id: int, category: str, toe: str, split: str = "train") -> dict:
    return {
        "model_id": model_id,
        "model": f"M{model_id}",
        "category": category,
        "sub_category": category,
        "toe_shape": toe,
        "split": split,
        "views": ["main", "side"],
    }


def _embeddings(rows: list[dict]) -> dict[tuple[int, str], np.ndarray]:
    embeddings = {}
    for row in rows:
        model_id = int(row["model_id"])
        embeddings[(model_id, "main")] = _vector(model_id)
        embeddings[(model_id, "side")] = _vector(model_id + 1)
    return embeddings


def test_projection_is_l2_normalized() -> None:
    model = LinearProjection(4, 3)
    output = model(torch.eye(4))
    norms = torch.linalg.norm(output, dim=-1)
    assert output.shape == (4, 3)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_triplet_loss_is_zero_when_the_margin_is_already_met() -> None:
    anchor = torch.tensor([[1.0, 0.0]])
    positive = torch.tensor([[1.0, 0.0]])
    negative = torch.tensor([[0.0, 1.0]])
    assert float(cosine_triplet_loss(anchor, positive, negative, 0.2)) == 0.0


def test_pool_keeps_training_models_and_drops_reserved_and_unknown_labels() -> None:
    rows = [
        _row(1, "Heels", "round"),
        _row(2, "Heels", ""),
        _row(3, "Girls", "round"),
        _row(4, "Boots", "square", split="held_out"),
        _row(5, "Boots", "square"),
    ]
    embeddings = _embeddings(rows)
    category = projection_pool(rows, embeddings, projection="sub_category", blocked_ids={5})
    toe = projection_pool(rows, embeddings, projection="toe_shape", blocked_ids={5})
    assert [row["model_id"] for row in category] == [1, 2]
    assert [row["model_id"] for row in toe] == [1]


def test_sampled_triplet_keeps_labels_views_and_training_ids() -> None:
    rows = []
    model_id = 1
    for category, toe in (("Heels", "round"), ("Boots", "square"), ("Shoes", "pointed")):
        for _ in range(4):
            rows.append(_row(model_id, category, toe))
            model_id += 1
    embeddings = _embeddings(rows)
    mined = mine_negatives(rows, embeddings, projection="sub_category")
    triplet = sample_triplet(
        rows,
        embeddings,
        mined,
        projection="sub_category",
        rng=random.Random(27),
        config=TrainConfig(),
    )
    views = {int(row["model_id"]): {"main", "side"} for row in rows}
    audit_triplet(
        triplet,
        train_ids={int(row["model_id"]) for row in rows},
        blocked_ids={99},
        manifest_views=views,
    )
    assert triplet["positive_label"] == triplet["anchor_label"]
    assert triplet["negative_label"] != triplet["anchor_label"]
    mined_views = {view for band in mined[(triplet["anchor_id"], triplet["anchor_view"])].values() for _, view in band}
    assert triplet["negative_view"] in mined_views


def test_model_balanced_rates_do_not_let_extra_views_dominate() -> None:
    rows = [
        {"model_id": 1, "view": "main", "truth": "Heels", "predicted": "Heels", "top1": True, "top5": True},
        {"model_id": 1, "view": "side", "truth": "Heels", "predicted": "Boots", "top1": False, "top5": True},
        {"model_id": 2, "view": "main", "truth": "Boots", "predicted": "Boots", "top1": True, "top5": True},
    ]
    summary = summarize_predictions(rows, ("Boots", "Heels"))
    assert summary["view"]["top1"] == 2 / 3
    assert summary["model_balanced"]["top1"] == 0.75
    assert summary["model_balanced"]["balanced_top1"] == 0.75
    assert summary["confusion"]["Heels"]["Boots"] == 1
