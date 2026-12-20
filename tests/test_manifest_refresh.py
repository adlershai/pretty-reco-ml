"""Manifest refresh diffs and source reconciliation. No database and no encoder."""

from __future__ import annotations

import json
from pathlib import Path

from embeddings.metric_catalog import build_manifest
from evaluation.manifest_refresh import (
    INDEX_ALIGNED,
    INDEX_STALE,
    coverage,
    diff_manifests,
    holdout_status,
    manifest_fingerprint,
    reconcile_sources,
    validation_status,
)

HOLDOUT_PATH = Path(__file__).resolve().parent.parent / "data" / "metric_holdout_ids.json"


def _models() -> list[dict]:
    return [
        {"id": 1, "model": "A", "sub_category": "Heels", "toe_shape": "round"},
        {"id": 2, "model": "B", "sub_category": "Heels", "toe_shape": "pointed"},
        {"id": 3, "model": "C", "sub_category": "Heels", "toe_shape": "square"},
        {"id": 4, "model": "D", "sub_category": "Heels", "toe_shape": None},
        {"id": 5, "model": "GIRL", "sub_category": "Low Heel", "toe_shape": "round"},
        {"id": 6, "model": "NEW", "sub_category": "Boots", "toe_shape": "round"},
        {"id": 7, "model": "MYSTERY", "sub_category": "New Arrivals", "toe_shape": None},
    ]


def _manifest(extra_keys: list[tuple[int, str]] | None = None) -> list[dict]:
    keys = [(1, "main"), (2, "main"), (2, "side"), (3, "main"), (4, "main"), (5, "main"), (6, "main")]
    if extra_keys:
        keys.extend(extra_keys)
    return build_manifest(
        _models(),
        keys,
        held_out_ids={4},
        toe_shape_status="present",
    )


def test_pinned_holdout_file_stays_at_264_ids() -> None:
    payload = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))
    assert len(payload["model_ids"]) == 264
    assert len(set(payload["model_ids"])) == 264


def test_new_model_joins_train_and_pinned_holdout_stays() -> None:
    current = _manifest()
    previous = [row for row in current if row["model"] != "NEW"]
    changes = diff_manifests(previous, current)
    assert [row["model"] for row in changes["new_models"]] == ["NEW"]
    assert changes["new_models"][0]["split"] == "train"
    status = holdout_status({4}, current)
    assert status["preserved"] is True
    assert status["unexpected_holdout"] == []
    by_model = {row["model"]: row["split"] for row in current}
    assert by_model["D"] == "held_out"
    assert by_model["GIRL"] == "excluded"
    assert by_model["MYSTERY"] == "unembedded"


def test_view_loss_and_category_change_are_reported() -> None:
    current = _manifest()
    previous = json.loads(json.dumps(current))
    for row in previous:
        if row["model"] == "B":
            row["views"] = ["main", "side", "pers"]
            row["category"] = "Shoes"
    changes = diff_manifests(previous, current)
    assert changes["view_changes"] == [
        {"model_id": 2, "model": "B", "added": [], "removed": ["pers"]},
    ]
    assert changes["category_changes"][0]["model"] == "B"
    assert changes["category_changes"][0]["category"] == ["Shoes", "Heels"]


def test_first_toe_labels_are_counted_not_listed_as_edits() -> None:
    current = _manifest()
    previous = []
    for row in current:
        if row["model"] == "NEW":
            continue
        older = dict(row)
        older["toe_shape"] = None
        older["toe_shape_status"] = "column_absent"
        previous.append(older)
    changes = diff_manifests(previous, current)
    assert changes["toe_shape"]["previous_status"] == "column_absent"
    assert changes["toe_shape"]["changed"] == []
    assert changes["toe_shape"]["filled"] == 4
    assert changes["new_models"][0]["model"] == "NEW"


def test_aligned_index_is_left_unchanged() -> None:
    manifest = _manifest()
    keys = [(int(row["model_id"]), view) for row in manifest for view in row["views"]]
    payload = {
        "embedding_model": "google/siglip-base-patch16-224",
        "rows": [{"model_id": model_id, "image_type": view} for model_id, view in keys],
    }
    report = reconcile_sources(
        manifest=manifest,
        embedding_keys=keys,
        index_payload=payload,
        pinned_holdout={4},
    )
    assert report["index_state"] == INDEX_ALIGNED
    assert report["manifest_matches_stored_embeddings"] is True
    assert report["actions"] == {
        "embeddings": "unchanged",
        "index": "unchanged",
        "reason": "stored embeddings match the active index",
    }
    assert report["holdout"]["preserved"] is True


def test_stale_index_is_reported_and_not_rebuilt() -> None:
    manifest = _manifest()
    keys = [(int(row["model_id"]), view) for row in manifest for view in row["views"]]
    payload = {
        "embedding_model": "google/siglip-base-patch16-224",
        "rows": [{"model_id": model_id, "image_type": view} for model_id, view in keys if view == "main"],
    }
    report = reconcile_sources(
        manifest=manifest,
        embedding_keys=keys,
        index_payload=payload,
        pinned_holdout={4},
    )
    assert report["index_state"] == INDEX_STALE
    assert report["actions"]["index"] == "unchanged"
    assert report["actions"]["embeddings"] == "unchanged"
    assert {item["view"] for item in report["stored_views_missing_from_index"]} == {"side"}
    assert any(item["model"] == "MYSTERY" for item in report["missing_labels"])
    assert any(item["model"] == "D" for item in report["missing_toe_shape"])
    assert all(item["model"] != "GIRL" for item in report["missing_toe_shape"])


def test_views_of_one_model_stay_on_one_split() -> None:
    manifest = _manifest(extra_keys=[(4, "side"), (4, "pers")])
    splits = {row["split"] for row in manifest if row["model"] == "D"}
    assert splits == {"held_out"}
    views = next(row["views"] for row in manifest if row["model"] == "D")
    assert views == ["main", "pers", "side"]
    stats = coverage(manifest)
    assert stats["splits"]["held_out"] == 1
    assert stats["trainable_missing_side"] == [1, 3, 6]


def test_detail_view_is_recorded_without_moving_the_holdout() -> None:
    current = _manifest(extra_keys=[(4, "det"), (6, "det")])
    previous = _manifest()
    changes = diff_manifests(previous, current)
    added = {row["model"]: row["added"] for row in changes["view_changes"]}
    assert added == {"D": ["det"], "NEW": ["det"]}
    assert changes["split_changes"] == []
    assert holdout_status({4}, current)["preserved"] is True
    detail = next(row for row in current if row["model"] == "D")
    assert detail["views"] == ["main", "det"]
    assert "det" not in next(row["views"] for row in current if row["model"] == "A")
    assert coverage(current)["views_embedded"]["det"] == 2


def test_reserved_girls_ids_stay_pinned_and_leave_the_cohort() -> None:
    models = [
        {"id": 1, "model": "A", "main_category": "WOMEN", "sub_category": "Heels", "toe_shape": "round"},
        {"id": 2, "model": "B", "main_category": "WOMEN", "sub_category": "Heels", "toe_shape": "pointed"},
        {"id": 3, "model": "C", "main_category": "WOMEN", "sub_category": "Heels", "toe_shape": "square"},
        {"id": 4, "model": "GIRL-HOLD", "main_category": "CHILDREN", "sub_category": "Ballerinas", "toe_shape": "round"},
        {"id": 5, "model": "GIRL-VAL", "main_category": "CHILDREN", "sub_category": "Ballerinas", "toe_shape": "round"},
    ]
    keys = [(index, "main") for index in range(1, 6)]
    manifest = build_manifest(models, keys, held_out_ids={4}, toe_shape_status="present")
    holdout = holdout_status({4}, manifest)
    validation = validation_status({5}, manifest)
    assert holdout["preserved"] is True
    assert holdout["held_out"] == 0
    assert holdout["reserved_excluded"][0]["model"] == "GIRL-HOLD"
    assert validation["preserved"] is True
    assert validation["still_train"] == 0
    assert validation["reserved_excluded"][0]["model"] == "GIRL-VAL"
    assert {row["model"]: row["split"] for row in manifest if row["model"] in {"A", "B", "C"}} == {
        "A": "train",
        "B": "train",
        "C": "train",
    }


def test_pinned_validation_stays_in_train_and_out_of_holdout() -> None:
    manifest = _manifest()
    clean = validation_status({1}, manifest)
    assert clean["preserved"] is True
    assert clean["still_train"] == 1
    leaked = validation_status({4}, manifest)
    assert leaked["preserved"] is False
    assert leaked["overlap_holdout"] == [4]


def test_fingerprint_ignores_row_order() -> None:
    manifest = _manifest()
    assert manifest_fingerprint(manifest) == manifest_fingerprint(list(reversed(manifest)))
