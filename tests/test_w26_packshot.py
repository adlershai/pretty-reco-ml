"""Packshot filename, model reconciliation, and cross-view exclusion. No encoder."""

from __future__ import annotations

from evaluation.w26_packshot import (
    cdn_filenames,
    choose_cdn_file,
    duplicate_groups,
    exclude_reference,
    model_still_present,
    parse_packshot_name,
    reconcile_model,
    reference_keys,
    summarize_runs,
)


def test_filenames_keep_every_known_view() -> None:
    assert parse_packshot_name("49166_008.jpg")["view"] == "main"
    assert parse_packshot_name("49166_008_pers.jpg")["model_code"] == "49166_008"
    assert parse_packshot_name("49166_008_side.jpg")["view"] == "side"
    assert parse_packshot_name("49166_008_det.jpg")["view"] == "det"
    unknown = parse_packshot_name("notes.txt")
    assert unknown["recognized"] is False
    assert unknown["file"] == "notes.txt"


def test_alias_is_used_only_when_it_is_unique() -> None:
    models = {"49166_008": 10, "37725.C": 20, "49452_F": 30, "49452.F": 31}
    exact = reconcile_model("49166_008", models)
    assert exact["status"] == "exact"
    assert exact["model_id"] == 10
    alias = reconcile_model("37725_C", models)
    assert alias["status"] == "alias"
    assert alias["model"] == "37725.C"
    ambiguous = reconcile_model("49452_F", models)
    assert ambiguous["status"] == "ambiguous"
    assert ambiguous["model_id"] == 30
    missing = reconcile_model("00000_000", models)
    assert missing["status"] == "missing"
    assert missing["model_id"] is None


def test_onfeet_and_inspiration_are_recognized_outside_the_index() -> None:
    onfeet = parse_packshot_name("49166_008_onfeet.jpg")
    inspiration = parse_packshot_name("40724.R_inspiration.jpg")
    assert onfeet["view"] == "onfeet"
    assert onfeet["model_code"] == "49166_008"
    assert inspiration["view"] == "inspiration"
    assert inspiration["model_code"] == "40724.R"
    keys = reference_keys(
        [(1, "main"), (1, "onfeet"), (1, "inspiration"), (1, "det")],
        model_ids={1},
    )
    assert keys == {(1, "main")}


def test_reference_index_excludes_det_and_other_models() -> None:
    keys = reference_keys(
        [(1, "main"), (1, "det"), (1, "side"), (2, "pers"), (9, "main")],
        model_ids={1, 2},
    )
    assert keys == {(1, "main"), (1, "side"), (2, "pers")}


def test_cross_view_keeps_the_model_but_drops_the_same_image() -> None:
    rows = [
        {"model_id": 1, "view": "main", "image_hash": "aaa"},
        {"model_id": 1, "view": "side", "image_hash": "aaa"},
        {"model_id": 1, "view": "pers", "image_hash": "bbb"},
        {"model_id": 2, "view": "main", "image_hash": "ccc"},
    ]
    kept = exclude_reference(rows, model_id=1, view="main", stored_hash="aaa", file_hash="aaa")
    assert [row["view"] for row in kept if row["model_id"] == 1] == ["pers"]
    assert model_still_present(kept, 1) is True
    alone = exclude_reference(
        [rows[0], rows[1]],
        model_id=1,
        view="main",
        stored_hash="aaa",
        file_hash="aaa",
    )
    assert model_still_present(alone, 1) is False
    assert duplicate_groups([("a.jpg", "aaa"), ("b.jpg", "aaa"), ("c.jpg", "")]) == [["a.jpg", "b.jpg"]]


def test_dot_code_tries_the_underscore_image_name() -> None:
    assert cdn_filenames("40724.R", "main") == ["40724.R.jpg", "40724_R.jpg"]
    assert cdn_filenames("40724.R", "pers") == ["40724.R_pers.jpg", "40724_R_pers.jpg"]
    assert cdn_filenames("49166_008", "side")[0] == "49166_008_side.jpg"


def test_cdn_file_prefers_the_stored_hash() -> None:
    listed = {"name": "40724.R.jpg", "sha256": "listed"}
    underscore = {"name": "40724_R.jpg", "sha256": "stored"}
    chosen = choose_cdn_file([listed, underscore], "stored")
    assert chosen is not None
    assert chosen["name"] == "40724_R.jpg"
    assert chosen["reason"] == "stored_hash"
    fallback = choose_cdn_file([listed], "stored")
    assert fallback is not None
    assert fallback["reason"] == "first_available"
    assert choose_cdn_file([], "stored") is None


def test_recall_skips_ineligible_queries() -> None:
    summary = summarize_runs(
        [
            {"run": "A", "view": "main", "eligible": True, "rank": 1, "tie": False},
            {"run": "A", "view": "main", "eligible": True, "rank": 6, "tie": False},
            {"run": "A", "view": "main", "eligible": False, "rank": None, "tie": False},
            {"run": "B", "view": "det", "eligible": True, "rank": 1, "tie": True},
        ]
    )
    main = summary["A:main"]
    assert main["eligible"] == 2
    assert main["ineligible"] == 1
    assert main["recall@1"] == 0.5
    assert main["recall@5"] == 0.5
    assert main["recall@10"] == 1
    assert main["mrr"] == (1 + (1 / 6)) / 2
    assert summary["B:det"]["ties"] == 1
