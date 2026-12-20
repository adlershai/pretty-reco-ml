"""Recognition-catalog manifest for later footwear metric learning.

Reads commercial ``models.sub_category``, ``models.main_category``, and
existing SigLIP rows. Does not change ranking, the verifier, or the sales
recommender, and does not write ``models.sub_category``. The manifest uses a
normalized label: Girls and Accessories replace the stored bucket name, and a
Girls category always carries sub_category Girls. A catalog
``main_category`` of CHILDREN or Girls is Girls, regardless of sub_category
or a model-code override.

``toe_shape`` is reported only when a caller supplies it. The payments
``models`` table has no ``toe_shape`` column; this step does not add one.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping

from embeddings.toe_shape import canonical_toe_shape

VIEWS = ("main", "pers", "side", "det")
EMBEDDING_MODEL = "google/siglip-base-patch16-224"
DEFAULT_HOLDOUT_FRACTION = 0.10
MIN_TRAIN_MODELS = 2

# Keys are matched after trimming, collapsing whitespace, and ignoring case.
# "Low Heel" is girls, not Heels. New Collection and Little Ones are girls,
# except the adult ballerina codes in BALLERINA_MODELS / BALLERINA_STYLES.
DEFAULT_CATEGORY_MAP: dict[str, str] = {
    "Ballerinas": "Ballerinas",
    "Classics": "Ballerinas",
    "Shoes": "Shoes",
    "Loafers": "Loafers",
    "Mules": "Loafers",
    "Heels": "Heels",
    "Boots": "Boots",
    "Sandals": "Sandals",
    "Low Heel": "Girls",
    "New Collection": "Girls",
    "Little Ones": "Girls",
    "Accessories": "Accessories",
}

# Labeled for the manifest, and kept out of projection training.
NON_TRAINING_CATEGORIES = frozenset({"Girls", "Accessories"})
# Original catalog membership. CHILDREN is the stored Girls category.
GIRLS_MAIN_CATEGORIES = frozenset({"children", "girls"})

# Adult ballerinas stored under a seasonal commercial label.
BALLERINA_MODELS = frozenset({"51074_004", "51074_010"})
BALLERINA_STYLES = frozenset({"46407"})
ACCESSORY_PREFIXES = ("69111_", "20237585")


def normalize_label(raw: Any) -> str:
    """Trim and collapse whitespace. Case is handled by the category lookup."""
    return " ".join(str(raw or "").split())


def map_sub_category(raw: Any, mapping: Mapping[str, str] | None = None) -> str | None:
    """Return a category after normalizing capitalization and whitespace."""
    text = normalize_label(raw)
    if not text:
        return None
    table = DEFAULT_CATEGORY_MAP if mapping is None else mapping
    folded = {normalize_label(key).casefold(): value for key, value in table.items()}
    mapped = folded.get(text.casefold())
    return str(mapped) if mapped else None


def is_girls_catalog(main_category: Any) -> bool:
    """True when the original catalog category is Girls."""
    return normalize_label(main_category).casefold() in GIRLS_MAIN_CATEGORIES


def map_training_category(
    model: Any,
    raw: Any,
    mapping: Mapping[str, str] | None = None,
    main_category: Any = None,
) -> str | None:
    """Category for one model. Catalog Girls membership wins over other labels."""
    if is_girls_catalog(main_category):
        return "Girls"
    code = str(model or "").strip()
    style = code.split(".", 1)[0]
    if code in BALLERINA_MODELS or style in BALLERINA_STYLES:
        return "Ballerinas"
    if code.startswith(ACCESSORY_PREFIXES):
        return "Accessories"
    return map_sub_category(raw, mapping)


def choose_held_out(
    models: list[dict[str, Any]],
    *,
    fraction: float = DEFAULT_HOLDOUT_FRACTION,
    minimum_train: int = MIN_TRAIN_MODELS,
    pinned: set[int] | None = None,
) -> set[int]:
    """Model ids reserved from projection training.

    A pinned set is reused as-is. Eligible pinned ids stay held out when new
    models are added. Pass pinned=None to choose a new split: newest eligible
    ids, leaving at least ``minimum_train`` models in each category.
    """
    if minimum_train < 1:
        raise ValueError("minimum_train must be at least 1")
    if fraction < 0 or fraction >= 1:
        raise ValueError("holdout fraction must be in [0, 1)")
    eligible = [
        row
        for row in models
        if row.get("category") and list(row.get("views") or [])
    ]
    eligible_ids = {int(row["model_id"]) for row in eligible}
    if pinned is not None:
        return {int(model_id) for model_id in pinned if int(model_id) in eligible_ids}
    target = int(round(len(eligible) * float(fraction)))
    if target <= 0:
        return set()
    counts = Counter(str(row["category"]) for row in eligible)
    remaining = dict(counts)
    held: set[int] = set()
    ordered = sorted(eligible, key=lambda row: int(row["model_id"]), reverse=True)
    for row in ordered:
        if len(held) >= target:
            break
        category = str(row["category"])
        if remaining.get(category, 0) <= minimum_train:
            continue
        held.add(int(row["model_id"]))
        remaining[category] -= 1
    return held


def build_manifest(
    models: list[dict[str, Any]],
    embedding_keys: list[tuple[int, str]],
    *,
    mapping: Mapping[str, str] | None = None,
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION,
    held_out_ids: set[int] | None = None,
    embedding_model: str = EMBEDDING_MODEL,
    toe_shape_status: str = "column_absent",
) -> list[dict[str, Any]]:
    """One row per model. Embeddings stay in reco_model_image_embeddings."""
    views_by_model: dict[int, list[str]] = {}
    for model_id, image_type in embedding_keys:
        view = str(image_type or "").strip()
        if view not in VIEWS:
            continue
        views_by_model.setdefault(int(model_id), [])
        if view not in views_by_model[int(model_id)]:
            views_by_model[int(model_id)].append(view)

    draft: list[dict[str, Any]] = []
    for row in models:
        model_id = int(row["id"] if "id" in row else row["model_id"])
        raw = row.get("sub_category")
        category = map_training_category(
            row.get("model"),
            raw,
            mapping,
            main_category=row.get("main_category"),
        )
        stored = normalize_label(raw)
        if category in NON_TRAINING_CATEGORIES:
            stored = category
        present = [view for view in VIEWS if view in views_by_model.get(model_id, [])]
        draft.append(
            {
                "model_id": model_id,
                "model": str(row.get("model") or ""),
                "sub_category": stored,
                "category": category,
                "toe_shape": row.get("toe_shape"),
                "views": present,
            }
        )

    trainable = [row for row in draft if row["category"] not in NON_TRAINING_CATEGORIES]
    held = choose_held_out(
        trainable,
        fraction=holdout_fraction,
        pinned=held_out_ids,
    )
    train_counts = Counter(
        str(row["category"])
        for row in trainable
        if row["category"] and row["views"] and int(row["model_id"]) not in held
    )
    manifest: list[dict[str, Any]] = []
    for row in sorted(draft, key=lambda item: int(item["model_id"])):
        category = row["category"]
        if not row["views"]:
            split = "unembedded"
        elif not category or category in NON_TRAINING_CATEGORIES:
            split = "excluded"
        elif int(row["model_id"]) in held:
            split = "held_out"
        else:
            split = "train"
        count = int(train_counts.get(str(category), 0)) if category and split == "train" else 0
        manifest.append(
            {
                "model_id": row["model_id"],
                "model": row["model"],
                "sub_category": row["sub_category"],
                "category": category,
                "toe_shape": (
                    canonical_toe_shape(row.get("toe_shape"))
                    if toe_shape_status == "present"
                    else None
                ),
                "toe_shape_status": toe_shape_status,
                "split": split,
                "views": row["views"],
                "missing_views": [view for view in VIEWS if view not in row["views"]],
                "embedding_model": embedding_model,
                "train_category_count": count if split == "train" else None,
                "balance_weight": (round(1.0 / count, 8) if count else None),
            }
        )
    return manifest


def categories_under_minimum(
    manifest: list[dict[str, Any]],
    *,
    minimum_train: int = MIN_TRAIN_MODELS,
) -> dict[str, dict[str, int]]:
    """Footwear categories that cannot supply two distinct training models."""
    eligible: Counter[str] = Counter()
    trained: Counter[str] = Counter()
    for row in manifest:
        category = row.get("category")
        if not category or category in NON_TRAINING_CATEGORIES:
            continue
        if row.get("split") in {"train", "held_out"}:
            eligible[str(category)] += 1
        if row.get("split") == "train":
            trained[str(category)] += 1
    short: dict[str, dict[str, int]] = {}
    for category, count in sorted(eligible.items()):
        train_count = int(trained[category])
        if count < minimum_train or train_count < minimum_train:
            short[category] = {"eligible": count, "train": train_count}
    return short


def summarize(manifest: list[dict[str, Any]], *, holdout_fraction: float) -> dict[str, Any]:
    raw = Counter(row["sub_category"] or "(empty)" for row in manifest)
    mapped = Counter(str(row["category"]) for row in manifest if row["category"])
    unmapped = Counter(
        row["sub_category"] or "(empty)"
        for row in manifest
        if not row["category"]
    )
    splits = Counter(row["split"] for row in manifest)
    view_counts = {view: 0 for view in VIEWS}
    missing_by_view = {view: Counter() for view in VIEWS}
    missing_listed = {view: [] for view in VIEWS}
    for row in manifest:
        label = str(row["category"] or row["sub_category"] or "(empty)")
        for view in row["views"]:
            view_counts[view] += 1
        for view in row["missing_views"]:
            missing_by_view[view][label] += 1
            if view not in {"pers", "det"}:
                missing_listed[view].append(
                    {
                        "model_id": row["model_id"],
                        "model": row["model"],
                        "sub_category": row["sub_category"],
                    }
                )
    return {
        "models": len(manifest),
        "embedding_model": EMBEDDING_MODEL,
        "holdout_fraction": holdout_fraction,
        "holdout_rule": (
            "Persisted model ids stay held out across catalog updates. A new split "
            "is chosen only when requested: newest footwear model ids that already "
            "have a SigLIP view, leaving at least two training models in each "
            "category. All views of a model stay in one split. Girls, Accessories, "
            "unmapped labels, and models with no embeddings are not used to train "
            "or to hold out. Existing embedding rows are not rewritten."
        ),
        "minimum_train_models": MIN_TRAIN_MODELS,
        "categories_under_two_training_models": categories_under_minimum(manifest),
        "by_raw_sub_category": dict(raw.most_common()),
        "by_mapped_category": dict(mapped.most_common()),
        "unmapped": dict(unmapped.most_common()),
        "splits": dict(splits),
        "views_embedded": view_counts,
        "missing_views_by_category": {
            view: dict(counts.most_common()) for view, counts in missing_by_view.items()
        },
        "models_missing_main": missing_listed["main"],
        "models_missing_side": missing_listed["side"],
        "toe_shape": manifest[0]["toe_shape_status"] if manifest else "column_absent",
        "siglip": "frozen",
    }
