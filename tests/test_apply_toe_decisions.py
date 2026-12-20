from evaluation.apply_toe_decisions import plan_updates, target_toe


def test_keep_confirms_the_stored_toe_and_a_change_is_separate():
    decisions = [
        {"model_id": "1", "model": "A", "current_toe": "round", "decision": "keep"},
        {"model_id": "2", "model": "B", "current_toe": "round", "decision": "square"},
    ]
    stored = {
        1: {"model": "A", "toe_shape": "round"},
        2: {"model": "B", "toe_shape": "round"},
    }
    planned = plan_updates(decisions, stored)
    assert planned["discrepancies"] == []
    assert planned["ready"][0]["to_toe"] == "round"
    assert planned["ready"][0]["changed"] is False
    assert planned["ready"][1]["to_toe"] == "square"
    assert planned["ready"][1]["changed"] is True
    assert target_toe(decisions[0]) == "round"


def test_a_code_or_label_mismatch_is_not_written():
    decisions = [
        {"model_id": "9", "model": "CODE", "current_toe": "square", "decision": "keep"},
        {"model_id": "8", "model": "TOE", "current_toe": "round", "decision": "square"},
        {"model_id": "7", "model": "GONE", "current_toe": "round", "decision": "keep"},
    ]
    stored = {
        9: {"model": "OTHER", "toe_shape": "square"},
        8: {"model": "TOE", "toe_shape": "pointed"},
    }
    planned = plan_updates(decisions, stored)
    assert planned["ready"] == []
    assert [item["model"] for item in planned["discrepancies"]] == ["CODE", "TOE", "GONE"]
