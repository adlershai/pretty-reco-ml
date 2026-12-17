"""V3 labels: punctuation-equivalent SKUs, image-hash metrics, screenshot strata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from evaluation.retrieval_cases import (
    ReviewCase,
    clean_text,
    is_confirmed_sku,
    join_review_cases,
    normalize_model_key,
)
from evaluation.wati_labels import CONFIRMED

BOX_EVENTS = {1746, 1747, 1773}
DAMAGED_EVENTS = {1771, 1772, 1774}
KNOWN_SOCIAL = {1041, 1666}
KNOWN_WEBSITE = {845, 967, 1068, 1070, 1071, 1072, 1379, 1731, 1734, 1735, 1737}


@dataclass(frozen=True)
class LabeledExample:
    event_id: int
    s3_key: str
    expected_raw: str | None
    source: str
    conflicting: bool
    verdict: str
    predicted_model: str | None

    @property
    def expected_normalized(self) -> str | None:
        if not self.expected_raw:
            return None
        return normalize_model_key(self.expected_raw) or None

    @property
    def metrics_eligible(self) -> bool:
        return bool(self.expected_raw) and is_confirmed_sku(self.expected_raw) and not self.conflicting


def catalog_punctuation_collisions(models: Iterable[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for model in models:
        key = normalize_model_key(model)
        if not key:
            continue
        groups.setdefault(key, [])
        if model not in groups[key]:
            groups[key].append(model)
    return {key: values for key, values in groups.items() if len(values) > 1}


def build_labeled_examples(
    matches: Iterable[dict[str, str]],
    reviews: Iterable[dict[str, str]],
) -> list[LabeledExample]:
    match_rows = {int(str(row.get("event_id") or "0")): row for row in matches if row.get("event_id")}
    reviewed = {case.event_id: case for case in join_review_cases(matches, reviews)}
    examples: list[LabeledExample] = []
    seen: set[int] = set()

    def add_from_review(case: ReviewCase) -> None:
        if case.verdict == "correct" and is_confirmed_sku(case.predicted_model):
            expected = case.predicted_model
            source = "review_correct"
        elif case.verdict == "wrong" and case.label_kind == "confirmed_sku":
            expected = case.expected_model
            source = "review_wrong"
        elif case.event_id in CONFIRMED and not case.conflicting_history:
            expected = CONFIRMED[case.event_id]
            source = "confirmed_set"
        else:
            expected = None
            source = case.label_kind
        examples.append(
            LabeledExample(
                event_id=case.event_id,
                s3_key=case.s3_key,
                expected_raw=expected,
                source=source,
                conflicting=case.conflicting_history,
                verdict=case.verdict,
                predicted_model=case.predicted_model,
            )
        )

    for case in reviewed.values():
        add_from_review(case)
        seen.add(case.event_id)

    for event_id, expected in CONFIRMED.items():
        if event_id in seen:
            continue
        row = match_rows.get(event_id, {})
        examples.append(
            LabeledExample(
                event_id=event_id,
                s3_key=clean_text(row.get("s3_key")) or "",
                expected_raw=expected,
                source="confirmed_set",
                conflicting=False,
                verdict="confirmed",
                predicted_model=clean_text(row.get("matched_model")),
            )
        )
        seen.add(event_id)

    examples.sort(key=lambda item: item.event_id)
    return examples


def classify_screenshot(event_id: int, *, tall: bool, pale_panel: bool, hero_reason: str) -> str:
    if event_id in BOX_EVENTS:
        return "box_label"
    if event_id in DAMAGED_EVENTS:
        return "damaged"
    if event_id in KNOWN_SOCIAL:
        return "social"
    if event_id in KNOWN_WEBSITE:
        return "website"
    if pale_panel and tall:
        return "website"
    if hero_reason == "chrome_strip" and tall:
        return "social"
    if tall:
        return "screenshot_other"
    return "photo"


def unique_image_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One row per original-image hash for aggregate metrics."""
    groups: dict[str, list[dict[str, Any]]] = {}
    missing = 0
    for row in rows:
        digest = str(row.get("image_sha256") or "")
        if not digest:
            missing += 1
            continue
        groups.setdefault(digest, []).append(row)
    unique: list[dict[str, Any]] = []
    conflicts = 0
    for digest, items in sorted(groups.items(), key=lambda pair: pair[1][0]["event_id"]):
        expecteds = {str(item.get("expected_normalized") or "") for item in items if item.get("metrics_eligible")}
        expecteds.discard("")
        if len(expecteds) > 1:
            conflicts += 1
            continue
        eligible = [item for item in items if item.get("metrics_eligible")]
        chosen = (eligible or items)[0]
        unique.append(chosen)
    return unique, {
        "hash_groups": len(groups),
        "unique_images": len(unique),
        "label_conflicts_same_hash": conflicts,
        "missing_hash": missing,
    }
