"""Build the failed-WATI diagnostic set from the original match/review exports."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

SKU_RE = re.compile(r"^[0-9]{4,6}[._][A-Za-z0-9]+$")
S3_PUBLIC_BASE = "https://pb-il-app-images-1.s3.eu-central-1.amazonaws.com"
MEDIA_BASE = "https://media.adler.co.il"
AMBIGUOUS_LABELS = frozenset({"not_ours", "picture_of_damaged_shoe", "not_a_shoe", "not_shoe"})


def clean_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.upper() in {"NULL", "NONE", "N/A"}:
        return None
    return text


def is_confirmed_sku(value: str | None) -> bool:
    text = clean_text(value)
    if text is None:
        return False
    if text.lower() in AMBIGUOUS_LABELS:
        return False
    return bool(SKU_RE.fullmatch(text))


def normalize_model_key(value: str | None) -> str:
    return str(value or "").strip().replace(".", "_").upper()


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _sort_reviews(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    def key(row: dict[str, str]) -> tuple[str, int]:
        created = str(row.get("created_at") or "")
        try:
            ident = int(str(row.get("id") or "0"))
        except ValueError:
            ident = 0
        return (created, ident)

    return sorted(rows, key=key)


def parse_candidates(raw: Any) -> list[dict[str, Any]]:
    text = clean_text(raw)
    if text is None:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(payload, dict):
        payload = payload.get("candidates") or payload.get("models") or []
    if not isinstance(payload, list):
        return []
    rows: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        model = clean_text(item.get("model") or item.get("matched_model"))
        if not model:
            continue
        rows.append(item)
    return rows


def candidate_rank(candidates: list[dict[str, Any]], expected: str | None) -> int | None:
    needle = clean_text(expected)
    if not needle:
        return None
    for index, item in enumerate(candidates, start=1):
        model = clean_text(item.get("model") or item.get("matched_model"))
        if model == needle:
            return index
    return None


def candidate_rank_normalized(candidates: list[dict[str, Any]], expected: str | None) -> int | None:
    needle = normalize_model_key(expected)
    if not needle:
        return None
    for index, item in enumerate(candidates, start=1):
        model = clean_text(item.get("model") or item.get("matched_model"))
        if normalize_model_key(model) == needle:
            return index
    return None


def s3_key_forms(key: str) -> list[str]:
    text = str(key or "").strip().lstrip("/")
    if not text:
        return []
    forms = [text]
    if text.startswith("wati/"):
        forms.append(f"ops/{text}")
    if text.startswith("ops/wati/"):
        forms.append(text[len("ops/") :])
    unique: list[str] = []
    seen: set[str] = set()
    for item in forms:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def s3_candidate_urls(key: str) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for form in s3_key_forms(key):
        for base in (S3_PUBLIC_BASE, MEDIA_BASE):
            url = f"{base}/{form}"
            if url not in seen:
                seen.add(url)
                urls.append(url)
    return urls


def label_kind(verdict: str | None, correct_model: str | None) -> str:
    verdict_text = (clean_text(verdict) or "").lower()
    if verdict_text in {"not_shoe", "not_a_shoe"}:
        return "not_shoe"
    if is_confirmed_sku(correct_model):
        return "confirmed_sku"
    if clean_text(correct_model):
        return "ambiguous"
    return "unlabeled"


@dataclass
class ReviewCase:
    event_id: int
    s3_key: str
    verdict: str
    expected_model: str | None
    predicted_model: str | None
    label_kind: str
    reviewer: str | None
    reviewed_at: str | None
    conflicting_history: bool
    review_history: list[dict[str, str | None]]
    historical_candidates: list[dict[str, Any]]
    historical_expected_rank: int | None
    historical_expected_rank_normalized: int | None
    match_status: str | None
    match_image_kind: str | None
    match_score: str | None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_failed(self) -> bool:
        return self.verdict == "wrong"

    @property
    def is_confirmed_failed(self) -> bool:
        return self.is_failed and self.label_kind == "confirmed_sku"

    @property
    def metrics_eligible(self) -> bool:
        """Confirmed SKU failures excluding unresolved conflicting labels (issue #3 v2)."""
        return self.is_confirmed_failed and not self.conflicting_history


def join_review_cases(
    matches: Iterable[dict[str, str]],
    reviews: Iterable[dict[str, str]],
) -> list[ReviewCase]:
    match_by_event: dict[str, dict[str, str]] = {}
    for row in matches:
        event_id = clean_text(row.get("event_id"))
        if event_id:
            match_by_event[event_id] = row

    grouped: dict[str, list[dict[str, str]]] = {}
    for row in reviews:
        event_id = clean_text(row.get("event_id"))
        if not event_id:
            continue
        grouped.setdefault(event_id, []).append(row)

    cases: list[ReviewCase] = []
    for event_id, rows in grouped.items():
        ordered = _sort_reviews(rows)
        latest = ordered[-1]
        expecteds = [clean_text(row.get("correct_model")) for row in ordered]
        unique_expected = {item for item in expecteds if item}
        match = match_by_event.get(event_id, {})
        candidates = parse_candidates(latest.get("candidates_json")) or parse_candidates(
            match.get("candidates_json")
        )
        expected = clean_text(latest.get("correct_model"))
        predicted = clean_text(latest.get("predicted_model")) or clean_text(match.get("matched_model"))
        s3_key = clean_text(latest.get("s3_key")) or clean_text(match.get("s3_key")) or ""
        verdict = (clean_text(latest.get("verdict")) or "").lower()
        cases.append(
            ReviewCase(
                event_id=int(event_id),
                s3_key=s3_key,
                verdict=verdict,
                expected_model=expected,
                predicted_model=predicted,
                label_kind=label_kind(verdict, expected),
                reviewer=clean_text(latest.get("reviewer")),
                reviewed_at=clean_text(latest.get("created_at") or latest.get("reviewed_at")),
                conflicting_history=len(unique_expected) > 1,
                review_history=[
                    {
                        "id": clean_text(row.get("id")),
                        "verdict": clean_text(row.get("verdict")),
                        "correct_model": clean_text(row.get("correct_model")),
                        "created_at": clean_text(row.get("created_at")),
                    }
                    for row in ordered
                ],
                historical_candidates=candidates,
                historical_expected_rank=candidate_rank(candidates, expected),
                historical_expected_rank_normalized=candidate_rank_normalized(candidates, expected),
                match_status=clean_text(match.get("status")),
                match_image_kind=clean_text(match.get("image_kind")),
                match_score=clean_text(match.get("score")),
            )
        )
    cases.sort(key=lambda case: case.event_id)
    return cases


def failed_cases(cases: Iterable[ReviewCase]) -> list[ReviewCase]:
    return [case for case in cases if case.is_failed]


def load_failed_cases(matches_path: Path, reviews_path: Path) -> list[ReviewCase]:
    return failed_cases(join_review_cases(load_csv_rows(matches_path), load_csv_rows(reviews_path)))
