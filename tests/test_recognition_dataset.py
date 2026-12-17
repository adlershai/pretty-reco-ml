"""Split isolation, verified labels, shop pages, and baseline metrics. No encoder."""

from __future__ import annotations

import json
from pathlib import Path

from embeddings.metric_catalog import build_manifest
from evaluation.product_screenshots import capture_queries
from evaluation.recognition_dataset import (
    apply_validation,
    catalog_queries,
    choose_validation_ids,
    classify_shop_products,
    historical_queries,
    index_models,
    leakage_errors,
    screenshot_queries,
)
from evaluation.recognition_metrics import paired_baseline, score_retrieval, score_verifier, summarize_baseline

HOLDOUT_PATH = Path(__file__).resolve().parent.parent / "data" / "metric_holdout_ids.json"


def _manifest() -> list[dict]:
    models = [
        {"id": 1, "model": "OLD", "sub_category": "Heels", "toe_shape": "round"},
        {"id": 2, "model": "MID", "sub_category": "Heels", "toe_shape": "pointed"},
        {"id": 3, "model": "NEW", "sub_category": "Heels", "toe_shape": "square"},
        {"id": 4, "model": "HOLD", "sub_category": "Heels", "toe_shape": "round"},
        {"id": 5, "model": "52792_006", "sub_category": "Ballerinas", "toe_shape": "round"},
        {"id": 6, "model": "GIRL", "sub_category": "Low Heel", "toe_shape": "round"},
    ]
    keys = [(row["id"], "main") for row in models] + [(4, "side"), (5, "side")]
    return build_manifest(models, keys, held_out_ids={4}, toe_shape_status="present")


def test_validation_comes_from_train_and_skips_holdout() -> None:
    manifest = _manifest()
    validation = choose_validation_ids(manifest, fraction=0.5, pinned=None)
    assert 4 not in validation
    assigned = apply_validation(manifest, validation)
    assert leakage_errors(assigned) == []
    by_model = {row["model"]: row["split"] for row in assigned}
    assert by_model["HOLD"] == "held_out"
    assert by_model["GIRL"] == "excluded"
    assert by_model["52792_006"] in {"train", "validation"}
    train_ids = {int(row["model_id"]) for row in manifest if row["split"] == "train"}
    assert validation <= train_ids
    pinned = choose_validation_ids(manifest, pinned=validation | {4, 999})
    assert pinned == validation


def test_new_train_model_stays_out_of_a_pinned_validation_split() -> None:
    manifest = _manifest()
    extended = manifest + [
        {
            "model_id": 9,
            "model": "LATER",
            "split": "train",
            "category": "Heels",
            "views": ["main"],
            "toe_shape": "round",
        }
    ]
    kept = choose_validation_ids(extended, pinned={3})
    assert kept == {3}
    again = apply_validation(extended, kept)
    assert next(row["split"] for row in again if row["model"] == "LATER") == "train"
    assert next(row["split"] for row in again if row["model"] == "NEW") == "validation"


def test_confirmed_label_wins_and_unverified_predictions_drop() -> None:
    catalog, ambiguous = index_models(_manifest())
    queries, dropped = historical_queries(
        catalog,
        ambiguous_models=ambiguous,
        supplied=[
            {"event_id": 845, "verified_model": "WRONG", "predicted_model": "WRONG"},
            {"event_id": 865, "verified_model": "52792_006", "provenance": "guess"},
            {"event_id": 999, "predicted_model": "OLD"},
            {
                "event_id": 1000,
                "verified_model": "OLD",
                "provenance": "human review",
                "image_url": "https://example.com/old.jpg",
            },
        ],
        confirmed={845: "52792_006"},
    )
    by_event = {row["event_id"]: row for row in queries}
    assert by_event[845]["model"] == "52792_006"
    assert by_event[845]["model_id"] == 5
    assert by_event[845]["label_conflict"] is True
    assert by_event[845]["category"] == "Ballerinas"
    assert by_event[845]["toe_shape"] == "round"
    assert by_event[1000]["provenance"] == "human review"
    assert by_event[1000]["counts_as_identity"] is True
    reasons = {row["event_id"]: row["reason"] for row in dropped}
    assert reasons[865] == "uncertain"
    assert reasons[999] == "unverified"


def test_shop_page_is_exact_and_on_the_shop_host() -> None:
    ready = classify_shop_products(
        "52792_006",
        [{"sku": "52792_006375", "permalink": "https://www.prettyballerinas.co.il/product/other/"},
         {"sku": "52792_006", "permalink": "https://www.prettyballerinas.co.il/product/ella-52792-006/"}],
    )
    assert ready["status"] == "ready"
    assert ready["page_url"] == "https://www.prettyballerinas.co.il/product/ella-52792-006"
    ambiguous = classify_shop_products(
        "52792_006",
        [
            {"sku": "52792_006", "permalink": "https://www.prettyballerinas.co.il/product/a/"},
            {"sku": "52792_006", "permalink": "https://www.prettyballerinas.co.il/product/b/"},
        ],
    )
    assert ambiguous["status"] == "ambiguous"
    missing = classify_shop_products(
        "52792_006",
        [{"sku": "OTHER", "permalink": "https://www.prettyballerinas.co.il/product/no/"}],
    )
    assert missing["status"] == "unavailable"
    off_site = classify_shop_products(
        "52792_006",
        [{"sku": "52792_006", "permalink": "https://example.com/product/ella/"}],
    )
    assert off_site["reason"] == "off_site"


def test_catalog_self_match_is_not_identity_evidence() -> None:
    manifest = apply_validation(_manifest(), {3})
    structural = catalog_queries(manifest)
    assert structural
    assert all(row["counts_as_identity"] is False and row["catalog_overlap"] is True for row in structural)
    assert {row["split"] for row in structural} == {"held_out"}
    pages = {"52792_006": {"status": "ready", "page_url": "https://www.prettyballerinas.co.il/product/ella/"}}
    shots = screenshot_queries(manifest, pages)
    shot = next(row for row in shots if row["model"] == "52792_006")
    assert shot["counts_as_identity"] is True
    assert shot["catalog_overlap"] is False
    held = next(row for row in shots if row["model"] == "HOLD")
    assert held["unavailable_reason"] == "no_shop_page"
    assert held["counts_as_identity"] is False


def test_metrics_separate_misses_catalog_gaps_and_verifier() -> None:
    rows = [
        {
            "source": "historical",
            "split": "train",
            "counts_as_identity": True,
            **score_retrieval(
                expected="A",
                candidates=["A", "B"],
                in_catalog=True,
                ran=True,
                expected_category="Heels",
                expected_toe="round",
                top_category="Heels",
                top_toe="round",
                verifier={"model": "A"},
            ),
        },
        {
            "source": "historical",
            "split": "validation",
            "counts_as_identity": True,
            **score_retrieval(
                expected="B",
                candidates=["C", "D", "E", "F", "G", "B"],
                in_catalog=True,
                ran=True,
                expected_category="Boots",
                expected_toe="pointed",
                top_category="Heels",
                top_toe="round",
                verifier={"abstained": True},
            ),
        },
        {
            "source": "screenshot",
            "split": "held_out",
            "counts_as_identity": True,
            **score_retrieval(
                expected="C",
                candidates=["D"],
                in_catalog=True,
                ran=True,
                verifier={"model": "D"},
            ),
        },
        {
            "source": "historical",
            "split": "unknown",
            "counts_as_identity": True,
            **score_retrieval(expected="GONE", candidates=["A"], in_catalog=False, ran=True),
        },
        {
            "source": "catalog",
            "split": "held_out",
            "counts_as_identity": False,
            **score_retrieval(expected="HOLD", candidates=["OTHER"], in_catalog=True, ran=True),
        },
    ]
    summary = summarize_baseline(rows)
    identity = summary["identity"]
    assert identity["scored"] == 3
    assert identity["out_of_catalog"] == 1
    assert identity["recall@1"] == 1 / 3
    assert identity["recall@5"] == 1 / 3
    assert identity["recall@10"] == 2 / 3
    assert identity["mrr"] == (1 + (1 / 6) + 0) / 3
    assert identity["category_mismatch_rate"] == 0.5
    assert identity["toe_shape_mismatch_rate"] == 0.5
    assert identity["verifier"]["accuracy"] == 1 / 3
    assert identity["verifier"]["abstention"] == 1 / 3
    assert identity["verifier"]["false_acceptance"] == 1 / 3
    assert summary["structural"]["recall@1"] == 0
    assert summary["structural"]["queries"] == 1
    assert score_verifier("A", None) == "not_run"


def test_paired_baseline_uses_the_same_scored_queries() -> None:
    def row(query_id: str, rank: int | None) -> dict:
        return {
            "query_id": query_id,
            "source": "historical",
            "split": "train",
            "counts_as_identity": True,
            "outcome": "hit" if rank else "miss",
            "rank": rank,
            "recall@1": bool(rank and rank <= 1),
            "recall@5": bool(rank and rank <= 5),
            "recall@10": bool(rank and rank <= 10),
        }

    compared = paired_baseline(
        [row("q1", None), row("q2", 1)],
        [row("q1", 1), row("q2", 1), {"query_id": "extra", "counts_as_identity": True, "outcome": "hit", "rank": 1}],
    )
    assert compared["paired_query_ids"] == 2
    assert compared["identity"]["three_view"]["recall@1"] == 0.5
    assert compared["identity"]["four_view"]["recall@1"] == 1
    assert compared["identity"]["delta"]["recall@1"] == 0.5
    assert compared["by_source"]["historical"]["four_view"]["scored"] == 2


def test_screenshot_failure_does_not_invent_an_image(tmp_path: Path) -> None:
    queries = [
        {
            "query_id": "screenshot:5",
            "source": "screenshot",
            "page_url": "https://www.prettyballerinas.co.il/product/ella/",
            "unavailable_reason": None,
            "counts_as_identity": True,
        }
    ]

    def fetch(_url: str) -> bytes:
        raise RuntimeError("timeout")

    updated = capture_queries(queries, tmp_path, fetch)
    assert updated[0]["unavailable_reason"] == "screenshot_failed"
    assert updated[0]["counts_as_identity"] is False
    assert "image_path" not in updated[0] or not updated[0]["image_path"]
    assert list(tmp_path.iterdir()) == []


def test_pinned_holdout_file_is_unchanged() -> None:
    payload = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))
    assert len(payload["model_ids"]) == 264
    assert len(set(payload["model_ids"])) == 264
