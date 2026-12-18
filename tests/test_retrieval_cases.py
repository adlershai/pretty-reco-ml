"""Join/label helpers for the issue #3 retrieval diagnostic. No SigLIP."""

from __future__ import annotations

import json

from evaluation.retrieval_cases import (
    candidate_rank,
    failed_cases,
    is_confirmed_sku,
    join_review_cases,
    label_kind,
    parse_candidates,
    s3_candidate_urls,
    s3_key_forms,
)
from evaluation.retrieval_diagnostic import apply_visual_evidence, recall_metrics, suspect_cause


def test_confirmed_sku_vs_ambiguous() -> None:
    assert is_confirmed_sku("49166_012")
    assert is_confirmed_sku("35663.PO")
    assert is_confirmed_sku("40724.R")
    assert not is_confirmed_sku("not_ours")
    assert not is_confirmed_sku("picture_of_damaged_shoe")
    assert not is_confirmed_sku("")


def test_s3_key_forms_cover_legacy_and_ops() -> None:
    assert s3_key_forms("wati/ticket/967.jpg") == [
        "wati/ticket/967.jpg",
        "ops/wati/ticket/967.jpg",
    ]
    assert s3_key_forms("ops/wati/ticket/967.jpg") == [
        "ops/wati/ticket/967.jpg",
        "wati/ticket/967.jpg",
    ]
    urls = s3_candidate_urls("ops/wati/ticket/967.jpg")
    assert urls[0].endswith("/ops/wati/ticket/967.jpg")
    assert any(item.endswith("/wati/ticket/967.jpg") for item in urls)


def test_latest_review_and_conflicting_history() -> None:
    matches = [
        {
            "event_id": "1773",
            "s3_key": "ops/wati/t/1773.jpg",
            "matched_model": "49493_E",
            "candidates_json": json.dumps([{"model": "49493_E"}, {"model": "49166_012"}]),
            "status": "matched",
        }
    ]
    reviews = [
        {
            "id": "23",
            "event_id": "1773",
            "s3_key": "ops/wati/t/1773.jpg",
            "predicted_model": "",
            "verdict": "wrong",
            "correct_model": "69166_012",
            "candidates_json": "",
            "created_at": "2026-10-08 11:45:39",
        },
        {
            "id": "31",
            "event_id": "1773",
            "s3_key": "ops/wati/t/1773.jpg",
            "predicted_model": "",
            "verdict": "wrong",
            "correct_model": "49166_012",
            "candidates_json": "",
            "created_at": "2026-10-09 15:10:19",
        },
        {
            "id": "2",
            "event_id": "969",
            "s3_key": "ops/wati/t/969.jpg",
            "predicted_model": "53698_003",
            "verdict": "correct",
            "correct_model": "",
            "candidates_json": "",
            "created_at": "2026-09-18 07:07:02",
        },
    ]
    cases = join_review_cases(matches, reviews)
    failed = failed_cases(cases)
    assert [case.event_id for case in failed] == [1773]
    case = failed[0]
    assert case.expected_model == "49166_012"
    assert case.conflicting_history is True
    assert case.label_kind == "confirmed_sku"
    assert case.historical_expected_rank == 2


def test_ambiguous_wrong_is_failed_but_not_confirmed() -> None:
    cases = join_review_cases(
        [{"event_id": "1733", "s3_key": "ops/wati/t/1733.jpg", "matched_model": "52048_A"}],
        [
            {
                "id": "1",
                "event_id": "1733",
                "s3_key": "ops/wati/t/1733.jpg",
                "verdict": "wrong",
                "correct_model": "not_ours",
                "created_at": "2026-10-08 11:00:00",
            }
        ],
    )
    assert cases[0].is_failed is True
    assert cases[0].is_confirmed_failed is False
    assert cases[0].label_kind == "ambiguous"
    assert label_kind("not_shoe", None) == "not_shoe"


def test_candidate_rank_and_causes() -> None:
    candidates = parse_candidates(json.dumps([{"model": "A"}, {"model": "B"}]))
    assert candidate_rank(candidates, "B") == 2
    assert suspect_cause({"label_kind": "confirmed_sku", "in_top10": True, "image_kind": "shoe"}) == "other"
    assert (
        suspect_cause(
            {
                "label_kind": "confirmed_sku",
                "in_top10": False,
                "in_top50": False,
                "image_kind": "shoe",
                "shoe_isolated": True,
                "crop_reason": "studio_panel",
            }
        )
        == "similarity_ranking"
    )
    assert (
        suspect_cause(
            {
                "label_kind": "confirmed_sku",
                "in_top10": False,
                "in_top50": True,
                "expected_rank": 18,
                "full_frame_expected_rank": 4,
                "image_kind": "shoe",
                "shoe_isolated": True,
                "crop_reason": "studio_panel",
            }
        )
        == "crop_isolation"
    )
    assert (
        suspect_cause(
            {
                "label_kind": "confirmed_sku",
                "in_top10": False,
                "in_top50": True,
                "expected_rank": 43,
                "full_frame_expected_rank": 43,
                "image_kind": "shoe",
                "shoe_isolated": False,
                "crop_reason": "full",
            }
        )
        == "similarity_ranking"
    )
    overridden = apply_visual_evidence(
        {"event_id": 1746, "suspected_cause": "crop_isolation", "label_kind": "confirmed_sku"}
    )
    assert overridden["suspected_cause"] == "other"
    assert "Shoebox" in overridden["notes"]


def test_recall_denominator_is_confirmed_readable_only() -> None:
    metrics = recall_metrics(
        [
            {"label_kind": "confirmed_sku", "expected_rank": 1, "absent_from_top50": False, "suspected_cause": "other"},
            {"label_kind": "confirmed_sku", "expected_rank": 15, "absent_from_top50": False, "suspected_cause": "similarity_ranking"},
            {"label_kind": "ambiguous", "expected_rank": None, "error": None},
            {"label_kind": "confirmed_sku", "error": "missing image", "expected_rank": None},
        ]
    )
    assert metrics["denominator"] == 2
    assert metrics["hits@10"] == 1
    assert metrics["recall@10"] == 0.5
    assert metrics["hits@20"] == 2
