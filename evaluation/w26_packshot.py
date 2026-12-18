"""Winter 2026 packshot diagnostic. Does not encode images or touch the live index."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

INDEX_VIEWS = ("main", "pers", "side")
KNOWN_VIEWS = ("main", "pers", "side", "det", "onfeet", "inspiration")
VIEW_SUFFIXES = (
    ("_inspiration", "inspiration"),
    ("_onfeet", "onfeet"),
    ("_pers", "pers"),
    ("_side", "side"),
    ("_det", "det"),
)


def parse_packshot_name(filename: str) -> dict[str, Any]:
    """Split a packshot filename into a model code and a view. Unknown names stay listed."""
    stem = Path(str(filename).replace("\\", "/")).name
    suffix = Path(stem).suffix.lower()
    stem = Path(stem).stem
    view = "main"
    code = stem
    for ending, name in VIEW_SUFFIXES:
        if stem.endswith(ending) and len(stem) > len(ending):
            view = name
            code = stem[: -len(ending)]
            break
    recognized = bool(code) and suffix in {".jpg", ".jpeg", ".png", ".webp"} and view in KNOWN_VIEWS
    return {
        "file": Path(filename).name,
        "model_code": code,
        "view": view if recognized else "",
        "recognized": recognized,
    }


def view_filename(code: str, view: str) -> str:
    text = str(code or "").strip()
    if view == "main":
        return f"{text}.jpg"
    return f"{text}_{view}.jpg"


def cdn_filenames(code: str, view: str) -> list[str]:
    """Listed spelling first, then the other dot/underscore spelling."""
    text = str(code or "").strip()
    names: list[str] = []
    spellings = [text] if text else []
    for alias in sorted(alias_codes(text)):
        if alias not in spellings:
            spellings.append(alias)
    for spelling in spellings:
        name = view_filename(spelling, view)
        if name not in names:
            names.append(name)
    return names


def choose_cdn_file(found: list[dict[str, str]], stored_hash: str) -> dict[str, str] | None:
    """Prefer the downloaded file whose sha256 is the stored embedding hash."""
    stored = str(stored_hash or "").strip()
    for item in found:
        if stored and item.get("sha256") == stored:
            return {**item, "reason": "stored_hash"}
    if not found:
        return None
    return {**found[0], "reason": "first_available"}


def read_model_list(path: Path) -> list[str]:
    codes: list[str] = []
    seen: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        code = line.strip()
        if not code or code in seen or code.startswith("#"):
            continue
        seen.add(code)
        codes.append(code)
    return codes


def alias_codes(code: str) -> set[str]:
    """The other spelling of a style/color code. Only the last separator changes."""
    text = str(code or "").strip()
    found = {text} if text else set()
    if "_" in text:
        head, _, tail = text.rpartition("_")
        if head and tail:
            found.add(f"{head}.{tail}")
    if "." in text:
        head, _, tail = text.rpartition(".")
        if head and tail:
            found.add(f"{head}_{tail}")
    return found


def reconcile_model(code: str, models_by_code: dict[str, int]) -> dict[str, Any]:
    """Match one filename code to a database model. Do not choose among several matches."""
    text = str(code or "").strip()
    exact_id = models_by_code.get(text)
    aliases = []
    for alias in sorted(alias_codes(text)):
        if alias == text or alias not in models_by_code:
            continue
        aliases.append({"model": alias, "model_id": int(models_by_code[alias])})
    if exact_id is not None and aliases:
        return {
            "status": "ambiguous",
            "model": text,
            "model_id": int(exact_id),
            "matches": [{"model": text, "model_id": int(exact_id)}, *aliases],
        }
    if exact_id is not None:
        return {"status": "exact", "model": text, "model_id": int(exact_id), "matches": []}
    if len(aliases) == 1:
        match = aliases[0]
        return {"status": "alias", "model": match["model"], "model_id": match["model_id"], "matches": aliases}
    if len(aliases) > 1:
        return {"status": "ambiguous", "model": "", "model_id": None, "matches": aliases}
    return {"status": "missing", "model": "", "model_id": None, "matches": []}


def duplicate_groups(items: Iterable[tuple[str, str]]) -> list[list[str]]:
    """Groups of file names that share one non-empty hash."""
    grouped: dict[str, list[str]] = {}
    for name, digest in items:
        text = str(digest or "").strip()
        if not text:
            continue
        grouped.setdefault(text, []).append(name)
    return [sorted(names) for names in grouped.values() if len(names) > 1]


def reference_keys(
    stored_keys: Iterable[tuple[int, str]],
    *,
    model_ids: set[int],
) -> set[tuple[int, str]]:
    """Stored main/pers/side keys for the frozen model list. Det is not a reference view."""
    allowed = {int(model_id) for model_id in model_ids}
    keys = set()
    for model_id, view in stored_keys:
        name = str(view or "").strip()
        if int(model_id) in allowed and name in INDEX_VIEWS:
            keys.add((int(model_id), name))
    return keys


def exclude_reference(
    rows: list[dict[str, Any]],
    *,
    model_id: int,
    view: str,
    stored_hash: str,
    file_hash: str,
) -> list[dict[str, Any]]:
    """Drop the query view and any other stored row of the same image. Keep the rest of the model."""
    kept = []
    file_digest = str(file_hash or "").strip()
    stored_digest = str(stored_hash or "").strip()
    for row in rows:
        same_view = int(row["model_id"]) == int(model_id) and str(row["view"]) == view
        digest = str(row.get("image_hash") or "").strip()
        same_image = bool(digest) and digest in {file_digest, stored_digest}
        if same_view or same_image:
            continue
        kept.append(row)
    return kept


def model_still_present(rows: list[dict[str, Any]], model_id: int) -> bool:
    return any(int(row["model_id"]) == int(model_id) for row in rows)


def rank_of_model(ranked: list[dict[str, Any]], model_id: int) -> int | None:
    for row in ranked:
        if int(row["model_id"]) == int(model_id):
            return int(row["rank"])
    return None


def is_tie(ranked: list[dict[str, Any]]) -> bool:
    if len(ranked) < 2:
        return False
    return abs(float(ranked[0]["score"]) - float(ranked[1]["score"])) <= 1e-5


def summarize_runs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Recall over eligible queries, grouped by run and view. Ineligible queries stay separate."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["run"]), str(row["view"])), []).append(row)
    summary = {}
    for key in sorted(groups):
        run, view = key
        items = groups[key]
        eligible = [item for item in items if item.get("eligible")]
        ineligible = len(items) - len(eligible)

        def recall(k: int) -> float | None:
            if not eligible:
                return None
            hits = sum(1 for item in eligible if item.get("rank") and int(item["rank"]) <= k)
            return hits / len(eligible)

        reciprocal = 0.0
        for item in eligible:
            rank = item.get("rank")
            if rank:
                reciprocal += 1.0 / float(rank)
        summary[f"{run}:{view}"] = {
            "run": run,
            "view": view,
            "queries": len(items),
            "eligible": len(eligible),
            "ineligible": ineligible,
            "failures": sum(1 for item in eligible if item.get("rank") != 1),
            "ties": sum(1 for item in eligible if item.get("tie")),
            "recall@1": recall(1),
            "recall@5": recall(5),
            "recall@10": recall(10),
            "mrr": (reciprocal / len(eligible)) if eligible else None,
        }
    return summary
