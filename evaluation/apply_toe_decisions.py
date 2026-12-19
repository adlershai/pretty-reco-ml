"""Apply the approved toe-label decisions. Does not encode or reindex.

Usage:
    python -m evaluation.apply_toe_decisions --dry-run
    python -m evaluation.apply_toe_decisions

A row is written only when the model id, model code, and stored toe match the
decision file. Every reviewed label is stored with toe_shape_source=manual.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from data.config import LOCAL_ROOT

DECISIONS_PATH = LOCAL_ROOT / "outputs" / "recognition_eval" / "toe_label_review" / "decisions.csv"
REPORT_PATH = DECISIONS_PATH.with_name("apply_report.json")
TOE_SHAPES = {"round", "square", "pointed"}


def load_decisions(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def target_toe(row: dict[str, str]) -> str:
    decision = str(row.get("decision") or "").strip().lower()
    if decision == "keep":
        return str(row.get("current_toe") or "").strip().lower()
    return decision


def plan_updates(decisions: list[dict[str, str]], stored_by_id: dict[int, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Ready rows match the stored id, code, and toe. Anything else is a discrepancy and is not written."""
    ready: list[dict[str, Any]] = []
    discrepancies: list[dict[str, Any]] = []
    for row in decisions:
        model_id = int(row["model_id"])
        code = str(row.get("model") or "")
        current = str(row.get("current_toe") or "").strip().lower()
        decision = str(row.get("decision") or "").strip().lower()
        stored = stored_by_id.get(model_id)
        problems: list[str] = []
        if stored is None:
            problems.append(f"{code} model_id {model_id} is missing")
        else:
            stored_code = str(stored.get("model") or "")
            stored_toe = str(stored.get("toe_shape") or "").strip().lower()
            if stored_code != code:
                problems.append(f"{code} model_id {model_id} is stored as {stored_code or 'blank'}")
            if stored_toe != current:
                problems.append(f"{code} toe_shape is {stored_toe or 'blank'}, not {current}")
        if decision == "keep":
            if current not in TOE_SHAPES:
                problems.append(f"{code} current toe {current or 'blank'} is not a label")
        elif decision not in TOE_SHAPES:
            problems.append(f"{code} decision {decision or 'blank'} is not a label")
        if problems:
            discrepancies.append({"model_id": model_id, "model": code, "problems": problems})
            continue
        target = target_toe(row)
        ready.append(
            {
                "model_id": model_id,
                "model": code,
                "from_toe": current,
                "to_toe": target,
                "changed": target != current,
                "split": row.get("split") or "",
            }
        )
    return {"ready": ready, "discrepancies": discrepancies}


def load_stored_models() -> dict[int, dict[str, Any]]:
    from data.config import load_dotenv
    from data.db_client import DbApiClient

    load_dotenv()
    rows = DbApiClient().select(
        "models",
        fields=["id", "model", "toe_shape", "toe_shape_source"],
        order_by="id ASC",
    )
    return {int(row["id"]): row for row in rows}


def apply_ready(ready: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from data.config import load_dotenv
    from data.db_client import DbApiClient

    load_dotenv()
    client = DbApiClient()
    written = []
    for row in ready:
        client.update(
            "models",
            int(row["model_id"]),
            ["toe_shape", "toe_shape_source", "toe_shape_model"],
            [row["to_toe"], "manual", "manual"],
        )
        written.append(row)
    return written


def reconcile(decisions: list[dict[str, str]], stored_by_id: dict[int, dict[str, Any]]) -> dict[str, Any]:
    matched = []
    failures = []
    for row in decisions:
        model_id = int(row["model_id"])
        expected = target_toe(row)
        stored = stored_by_id.get(model_id)
        stored_toe = "" if stored is None else str(stored.get("toe_shape") or "").strip().lower()
        stored_source = "" if stored is None else str(stored.get("toe_shape_source") or "").strip().lower()
        if stored is None or stored_toe != expected or stored_source != "manual":
            failures.append(
                {
                    "model_id": model_id,
                    "model": row.get("model"),
                    "expected_toe": expected,
                    "stored_toe": stored_toe,
                    "stored_source": stored_source,
                }
            )
            continue
        matched.append(model_id)
    return {"matched": len(matched), "failures": failures}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply approved toe-label decisions as manual labels")
    parser.add_argument("--decisions", type=Path, default=DECISIONS_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    decisions = load_decisions(args.decisions)
    stored = load_stored_models()
    planned = plan_updates(decisions, stored)
    report: dict[str, Any] = {
        "decisions": len(decisions),
        "ready": len(planned["ready"]),
        "changes": sum(1 for row in planned["ready"] if row["changed"]),
        "unchanged": sum(1 for row in planned["ready"] if not row["changed"]),
        "discrepancies": planned["discrepancies"],
        "dry_run": bool(args.dry_run),
    }
    if planned["discrepancies"] or args.dry_run:
        report["written"] = 0
    else:
        report["written"] = len(apply_ready(planned["ready"]))
        report["read_back"] = reconcile(decisions, load_stored_models())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    report = run(argv)
    print(json.dumps({key: report[key] for key in ("decisions", "ready", "changes", "unchanged", "written", "dry_run") if key in report}, indent=2))
    print(f"discrepancies {len(report['discrepancies'])}")
    failures = report.get("read_back", {}).get("failures", [])
    print(f"read_back_failures {len(failures)}")
    return 1 if report["discrepancies"] or failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
