"""Footwear metric-catalog labels and model-level holdout. No database."""

from __future__ import annotations

from embeddings.metric_catalog import (
    build_manifest,
    choose_held_out,
    map_sub_category,
    summarize,
)


def test_map_uses_exact_stored_strings() -> None:
    assert map_sub_category("Ballerinas") == "Ballerinas"
    assert map_sub_category(" Shoes ") == "Shoes"
    assert map_sub_category("Mules") == "Loafers"
    assert map_sub_category("heels") is None
    assert map_sub_category("loafers") is None
    assert map_sub_category("Low Heel") is None
    assert map_sub_category("New Collection") is None
    assert map_sub_category("") is None
    assert map_sub_category(None) is None


def test_holdout_is_newest_and_keeps_one_training_model() -> None:
    models = [
        {"model_id": 1, "category": "Boots", "views": ["main"]},
        {"model_id": 2, "category": "Boots", "views": ["main", "side"]},
        {"model_id": 3, "category": "Sandals", "views": ["side"]},
        {"model_id": 9, "category": "Ballerinas", "views": ["main"]},
        {"model_id": 10, "category": "Ballerinas", "views": ["main"]},
    ]
    first = choose_held_out(models, fraction=0.4)
    assert first == choose_held_out(models, fraction=0.4)
    assert 1 not in first or 2 not in first
    boots_held = {row["model_id"] for row in models if row["category"] == "Boots"} & first
    assert len(boots_held) <= 1
    assert max(first) == 10


def test_manifest_splits_and_balance_weight() -> None:
    models = [
        {"id": 1, "model": "A", "sub_category": "Ballerinas"},
        {"id": 2, "model": "B", "sub_category": "Mules"},
        {"id": 3, "model": "C", "sub_category": "Low Heel"},
        {"id": 4, "model": "D", "sub_category": "Ballerinas"},
        {"id": 5, "model": "E", "sub_category": "heels"},
        {"id": 6, "model": "F", "sub_category": "Boots"},
    ]
    keys = [
        (1, "main"),
        (1, "side"),
        (2, "main"),
        (4, "pers"),
        (5, "main"),
        (6, "main"),
    ]
    manifest = build_manifest(models, keys, holdout_fraction=0.5, toe_shape_status="column_absent")
    by_id = {row["model_id"]: row for row in manifest}
    assert by_id[3]["split"] == "unembedded"
    assert by_id[3]["category"] is None
    assert by_id[5]["split"] == "excluded"
    assert by_id[5]["category"] is None
    assert by_id[1]["views"] == ["main", "side"]
    assert by_id[1]["missing_views"] == ["pers"]
    assert by_id[1]["toe_shape"] is None
    assert by_id[1]["toe_shape_status"] == "column_absent"
    assert by_id[2]["category"] == "Loafers"
    train = [row for row in manifest if row["split"] == "train"]
    held = [row for row in manifest if row["split"] == "held_out"]
    assert held
    assert min(row["model_id"] for row in held) > min(row["model_id"] for row in train)
    for row in train:
        assert row["balance_weight"] == round(1.0 / row["train_category_count"], 8)
    for row in held:
        assert row["balance_weight"] is None
        assert row["views"]
    report = summarize(manifest, holdout_fraction=0.5)
    assert report["unmapped"]["Low Heel"] == 1
    assert report["unmapped"]["heels"] == 1
    assert report["by_mapped_category"]["Ballerinas"] == 2
    assert report["by_mapped_category"]["Loafers"] == 1
    assert report["siglip"] == "frozen"
    assert report["missing_views_by_category"]["pers"]["Ballerinas"] == 1
    assert {item["model"] for item in report["models_missing_main"]} == {"C", "D"}


def test_model_without_embeddings_is_not_held_out() -> None:
    models = [
        {"id": index, "model": f"M{index}", "sub_category": "Sandals"}
        for index in range(1, 6)
    ]
    keys = [(index, "main") for index in range(1, 5)]
    manifest = build_manifest(models, keys, holdout_fraction=0.5)
    bare = next(row for row in manifest if row["model_id"] == 5)
    assert bare["split"] == "unembedded"
    assert bare["missing_views"] == ["main", "pers", "side"]
    assert all(row["split"] != "held_out" or row["views"] for row in manifest)
