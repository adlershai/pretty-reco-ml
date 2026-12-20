"""Compare a regenerated recognition manifest with the previous one.

Reads labels and existing SigLIP keys. Does not encode images, rewrite
embedding rows, or rebuild the recognition index.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

from embeddings.metric_catalog import EMBEDDING_MODEL, NON_TRAINING_CATEGORIES, VIEWS

INDEX_ALIGNED = "aligned"
INDEX_ABSENT = "absent"
INDEX_STALE = "stale"


def manifest_fingerprint(rows: Iterable[dict[str, Any]]) -> str:
    """Stable id for one generated manifest. Order of rows does not matter."""
    payload = []
    for row in sorted(rows, key=lambda item: int(item["model_id"])):
        payload.append(
            {
                "model_id": int(row["model_id"]),
                "split": row.get("split"),
                "category": row.get("category"),
                "sub_category": row.get("sub_category"),
                "toe_shape": row.get("toe_shape"),
                "views": list(row.get("views") or []),
            }
        )
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def view_keys(pairs: Iterable[tuple[Any, Any]]) -> set[tuple[int, str]]:
    keys: set[tuple[int, str]] = set()
    for model_id, view in pairs:
        name = str(view or "").strip()
        if name not in VIEWS:
            continue
        try:
            keys.add((int(model_id), name))
        except (TypeError, ValueError):
            continue
    return keys


def index_view_keys(payload: dict[str, Any] | None) -> set[tuple[int, str]] | None:
    """Views stored in the active recognition-index cache. None when no cache."""
    if not payload:
        return None
    rows = payload.get("rows")
    if not isinstance(rows, list):
        return None
    return view_keys(
        (row.get("model_id"), row.get("image_type"))
        for row in rows
        if isinstance(row, dict)
    )


def manifest_view_keys(rows: Iterable[dict[str, Any]]) -> set[tuple[int, str]]:
    keys: set[tuple[int, str]] = set()
    for row in rows:
        model_id = int(row["model_id"])
        for view in row.get("views") or []:
            if view in VIEWS:
                keys.add((model_id, str(view)))
    return keys


def validation_status(pinned: set[int], manifest: list[dict[str, Any]]) -> dict[str, Any]:
    """Pinned validation ids stay in train and stay out of the holdout."""
    by_id = {int(row["model_id"]): row for row in manifest}
    pinned_ids = {int(model_id) for model_id in pinned}
    holdout = {int(row["model_id"]) for row in manifest if row.get("split") == "held_out"}
    overlap = sorted(pinned_ids & holdout)
    missing = sorted(model_id for model_id in pinned_ids if model_id not in by_id)
    moved = []
    reserved_excluded = []
    for model_id in sorted(pinned_ids - holdout - set(missing)):
        row = by_id[model_id]
        if row.get("split") == "excluded" and row.get("category") in NON_TRAINING_CATEGORIES:
            reserved_excluded.append(
                {
                    "model_id": model_id,
                    "model": row.get("model") or "",
                    "category": row.get("category"),
                    "split": row.get("split"),
                }
            )
            continue
        if row.get("split") != "train":
            moved.append(
                {
                    "model_id": model_id,
                    "model": row.get("model") or "",
                    "split": row.get("split"),
                }
            )
    return {
        "pinned": len(pinned_ids),
        "still_train": len(pinned_ids) - len(overlap) - len(missing) - len(moved) - len(reserved_excluded),
        "preserved": not overlap and not missing and not moved,
        "overlap_holdout": overlap,
        "missing_from_catalog": missing,
        "moved_off_train": moved,
        "reserved_excluded": reserved_excluded,
    }


def holdout_status(pinned: set[int], manifest: list[dict[str, Any]]) -> dict[str, Any]:
    """Pinned ids stay held out. Newly eligible models must not join that set."""
    by_id = {int(row["model_id"]): row for row in manifest}
    current = {int(row["model_id"]) for row in manifest if row.get("split") == "held_out"}
    pinned_ids = {int(model_id) for model_id in pinned}
    reserved_excluded = []
    missing = []
    for model_id in sorted(pinned_ids - current):
        row = by_id.get(model_id)
        if row and row.get("split") == "excluded" and row.get("category") in NON_TRAINING_CATEGORIES:
            reserved_excluded.append(
                {
                    "model_id": model_id,
                    "model": row.get("model") or "",
                    "category": row.get("category"),
                    "split": row.get("split"),
                }
            )
            continue
        missing.append(model_id)
    unexpected = sorted(current - pinned_ids)
    return {
        "pinned": len(pinned_ids),
        "held_out": len(current),
        "preserved": not missing and not unexpected,
        "missing_from_holdout": missing,
        "unexpected_holdout": unexpected,
        "reserved_excluded": reserved_excluded,
    }


def _identity(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_id": int(row["model_id"]),
        "model": row.get("model") or "",
        "split": row.get("split"),
        "category": row.get("category"),
        "views": list(row.get("views") or []),
    }


def diff_manifests(
    previous: list[dict[str, Any]],
    current: list[dict[str, Any]],
) -> dict[str, Any]:
    """What changed since the last manifest. Toe labels that did not exist before are counted, not listed one by one."""
    previous_by = {int(row["model_id"]): row for row in previous}
    current_by = {int(row["model_id"]): row for row in current}
    previous_ids = set(previous_by)
    current_ids = set(current_by)
    new_models = [_identity(current_by[model_id]) for model_id in sorted(current_ids - previous_ids)]
    removed_models = [_identity(previous_by[model_id]) for model_id in sorted(previous_ids - current_ids)]
    view_changes = []
    category_changes = []
    split_changes = []
    toe_filled = 0
    toe_still_null = 0
    toe_changed = []
    previous_had_toe = any(row.get("toe_shape_status") == "present" for row in previous)
    for model_id in sorted(previous_ids & current_ids):
        before = previous_by[model_id]
        after = current_by[model_id]
        before_views = set(before.get("views") or [])
        after_views = set(after.get("views") or [])
        if before_views != after_views:
            view_changes.append(
                {
                    "model_id": model_id,
                    "model": after.get("model") or "",
                    "added": sorted(after_views - before_views),
                    "removed": sorted(before_views - after_views),
                }
            )
        if before.get("category") != after.get("category") or before.get("sub_category") != after.get("sub_category"):
            category_changes.append(
                {
                    "model_id": model_id,
                    "model": after.get("model") or "",
                    "category": [before.get("category"), after.get("category")],
                    "sub_category": [before.get("sub_category"), after.get("sub_category")],
                }
            )
        if before.get("split") != after.get("split"):
            split_changes.append(
                {
                    "model_id": model_id,
                    "model": after.get("model") or "",
                    "split": [before.get("split"), after.get("split")],
                }
            )
        if not previous_had_toe:
            if after.get("toe_shape"):
                toe_filled += 1
            else:
                toe_still_null += 1
        elif before.get("toe_shape") != after.get("toe_shape"):
            toe_changed.append(
                {
                    "model_id": model_id,
                    "model": after.get("model") or "",
                    "toe_shape": [before.get("toe_shape"), after.get("toe_shape")],
                }
            )
    return {
        "new_models": new_models,
        "removed_models": removed_models,
        "view_changes": view_changes,
        "category_changes": category_changes,
        "split_changes": split_changes,
        "toe_shape": {
            "previous_status": "present" if previous_had_toe else "column_absent",
            "filled": toe_filled,
            "still_null": toe_still_null,
            "changed": toe_changed,
        },
    }


def _key_list(keys: set[tuple[int, str]]) -> list[dict[str, Any]]:
    return [
        {"model_id": model_id, "view": view}
        for model_id, view in sorted(keys)
    ]


def reconcile_sources(
    *,
    manifest: list[dict[str, Any]],
    embedding_keys: Iterable[tuple[Any, Any]],
    index_payload: dict[str, Any] | None,
    pinned_holdout: set[int],
    pinned_validation: set[int] | None = None,
) -> dict[str, Any]:
    """Compare catalog manifest, stored SigLIP keys, and the active index.

    The returned actions are always "unchanged". A stale index is recorded
    and left in place.
    """
    stored = view_keys(embedding_keys)
    declared = manifest_view_keys(manifest)
    indexed = index_view_keys(index_payload)
    index_model = ""
    if index_payload:
        index_model = str(index_payload.get("embedding_model") or "")
    if indexed is None:
        index_state = INDEX_ABSENT
        index_only: set[tuple[int, str]] = set()
        stored_not_indexed: set[tuple[int, str]] = set()
    else:
        index_only = indexed - stored
        stored_not_indexed = stored - indexed
        same_model = not index_model or index_model == EMBEDDING_MODEL
        index_state = INDEX_ALIGNED if same_model and not index_only and not stored_not_indexed else INDEX_STALE
    missing_labels = [
        {
            "model_id": int(row["model_id"]),
            "model": row.get("model") or "",
            "sub_category": row.get("sub_category") or "",
        }
        for row in manifest
        if not row.get("category")
    ]
    missing_toe = [
        {
            "model_id": int(row["model_id"]),
            "model": row.get("model") or "",
            "category": row.get("category"),
            "split": row.get("split"),
        }
        for row in manifest
        if row.get("category") not in NON_TRAINING_CATEGORIES
        and row.get("category")
        and row.get("split") in {"train", "held_out"}
        and not row.get("toe_shape")
    ]
    exclusions = [
        _identity(row)
        for row in manifest
        if row.get("split") == "excluded"
    ]
    unembedded = [
        _identity(row)
        for row in manifest
        if row.get("split") == "unembedded"
    ]
    return {
        "embedding_model": EMBEDDING_MODEL,
        "stored_views": len(stored),
        "manifest_views": len(declared),
        "manifest_matches_stored_embeddings": stored == declared,
        "index_state": index_state,
        "index_embedding_model": index_model or None,
        "index_views": None if indexed is None else len(indexed),
        "stored_views_missing_from_index": _key_list(stored_not_indexed),
        "index_views_missing_from_storage": _key_list(index_only),
        "manifest_views_missing_from_storage": _key_list(declared - stored),
        "stored_views_missing_from_manifest": _key_list(stored - declared),
        "missing_labels": missing_labels,
        "missing_toe_shape": missing_toe,
        "exclusions": exclusions,
        "unembedded": unembedded,
        "holdout": holdout_status(pinned_holdout, manifest),
        "validation": validation_status(pinned_validation or set(), manifest),
        "actions": {
            "embeddings": "unchanged",
            "index": "unchanged",
            "reason": (
                "stored embeddings match the active index"
                if index_state == INDEX_ALIGNED
                else "discrepancy recorded; embeddings and the index were not rebuilt"
            ),
        },
    }


def coverage(manifest: list[dict[str, Any]]) -> dict[str, Any]:
    splits: dict[str, int] = {}
    views = {view: 0 for view in VIEWS}
    missing_main = []
    missing_side = []
    toe_labeled = 0
    trainable = 0
    for row in manifest:
        split = str(row.get("split") or "")
        splits[split] = splits.get(split, 0) + 1
        present = set(row.get("views") or [])
        for view in present:
            if view in views:
                views[view] += 1
        if split in {"train", "held_out"}:
            trainable += 1
            if row.get("toe_shape"):
                toe_labeled += 1
            if "main" not in present:
                missing_main.append(int(row["model_id"]))
            if "side" not in present:
                missing_side.append(int(row["model_id"]))
    return {
        "models": len(manifest),
        "splits": splits,
        "views_embedded": views,
        "trainable_models": trainable,
        "toe_shape_labeled": toe_labeled,
        "trainable_missing_main": missing_main,
        "trainable_missing_side": missing_side,
    }
