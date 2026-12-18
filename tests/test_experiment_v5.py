"""Issue #3 v5 dual-path merge helpers. No SigLIP/OpenAI."""

from __future__ import annotations

from evaluation.v5_merge import MERGE_LIMIT, expected_in_hits, merge_retrieval_paths, merged_keys


def _hits(*models: str) -> list[dict[str, object]]:
    return [{"model": model, "score": 0.9 - index * 0.01, "best_image_type": "main"} for index, model in enumerate(models)]


def test_production_members_stay_first_and_extras_append() -> None:
    production = _hits("A_1", "B_1", "C_1")
    gpt = _hits("X_1", "A_1", "Y_1")
    merged = merge_retrieval_paths(production, gpt, prod_top=3, gpt_top=3, limit=5)
    assert [row["model"] for row in merged] == ["A_1", "B_1", "C_1", "X_1", "Y_1"]
    assert merged[0]["paths"] == ["production", "gpt56"]
    assert merged[3]["paths"] == ["gpt56"]
    assert merged[0]["prod_rank"] == 1
    assert merged[0]["gpt56_rank"] == 2


def test_punctuation_aliases_dedupe_keep_production_code() -> None:
    production = _hits("35663.PO", "A_1")
    gpt = _hits("35663_PO", "B_1")
    merged = merge_retrieval_paths(production, gpt, prod_top=2, gpt_top=2, limit=4)
    assert [row["model"] for row in merged] == ["35663.PO", "A_1", "B_1"]
    assert merged[0]["paths"] == ["production", "gpt56"]


def test_merge_limit_caps_gpt_only_extras() -> None:
    production = _hits(*[f"P_{i}" for i in range(10)])
    gpt = _hits(*[f"G_{i}" for i in range(10)])
    merged = merge_retrieval_paths(production, gpt, prod_top=10, gpt_top=10, limit=MERGE_LIMIT)
    assert len(merged) == MERGE_LIMIT
    assert [row["model"] for row in merged[:10]] == [f"P_{i}" for i in range(10)]
    assert [row["model"] for row in merged[10:]] == [f"G_{i}" for i in range(6)]


def test_expected_presence_uses_normalized_key() -> None:
    hits = _hits("40724.R", "51604_A")
    assert expected_in_hits(hits, "40724_R", top=10) is True
    assert expected_in_hits(hits, "54101_003", top=10) is False
    merged = merge_retrieval_paths(hits, _hits("54101_003"), prod_top=2, gpt_top=1, limit=4)
    assert "54101_003" in merged_keys(merged)
