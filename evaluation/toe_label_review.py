"""Focused toe-label review. Does not change labels or train.

Usage:
    python -m evaluation.toe_label_review

A shared numeric prefix is a review heuristic for possible color variants. It
does not mean those shoes have the same toe. Pair scores use one view per shoe,
main when that embedding exists, and are not a search over every pair of views.
Named cases are pinned for inspection. Similarity is not treated as a correction.
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from data.config import LOCAL_ROOT
from evaluation.image_match import catalog_image_url
from evaluation.negative_review import VIEW_ORDER, ViewVector, latest_manifest, load_jsonl, normalize

STYLE_RE = re.compile(r"^(\d+)")
CHECK_MODELS = ("49201_A", "49201_B", "52026_005", "51517_005", "52199_002", "51517_004")
PENDING_MODELS = ("52026_005", "51517_005", "52199_002", "51517_004")
APPROVED_CHECKS = (
    {"model": "49201_B", "field": "toe_shape", "expected": "square", "source": "manual"},
    {"model": "43283_EM", "field": "sub_category", "expected": "Loafers", "also": ("category", "Loafers")},
)
PAIR_LIMIT = 40
DECISIONS = ("keep", "round", "square", "pointed", "unsure")
DECISION_FIELDS = (
    "model",
    "model_id",
    "current_toe",
    "current_sub_category",
    "split",
    "decision",
    "comment",
)
OUT_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "toe_label_review"
REVIEW_PORT = 8765
CRITERIA = (
    "Round: the front edge is one continuous curve, with no corner and no flat section. "
    "Square: the front is blunt or has corners, including a soft square whose front is flat rather than curved. "
    "A soft square stays square. Do not relabel a round toe only because a similar shoe was marked square. "
    "Pointed: the toe continues to a tip or a narrow almond past the ball of the foot."
)
STYLE_GROUP_NOTE = (
    "A shared numeric prefix is only a review heuristic for possible color variants. "
    "It does not mean those shoes have the same toe."
)
SIMILARITY_NOTE = (
    "Each score uses one embedding per shoe: main when that view exists, otherwise pers, side, or det. "
    "This is not a search over every pair of views."
)
REVIEW_SCRIPT = """
<script>
const STORAGE_KEY = "toe-label-review-decisions";
function cards() {
  return Array.from(document.querySelectorAll("article.card[data-model]"));
}
function readCard(card) {
  return {
    model: card.dataset.model,
    model_id: card.dataset.modelId || "",
    current_toe: card.dataset.toe || "",
    current_sub_category: card.dataset.subCategory || "",
    split: card.dataset.split || "",
    decision: card.querySelector("select.decision").value,
    comment: card.querySelector("textarea.comment").value
  };
}
function siblings(model) {
  return cards().filter(card => card.dataset.model === model);
}
function copyTo(card, decision, comment) {
  card.querySelector("select.decision").value = decision;
  card.querySelector("textarea.comment").value = comment;
}
function reviewedRows() {
  const seen = new Map();
  cards().forEach(card => {
    const row = readCard(card);
    if (!seen.has(row.model)) seen.set(row.model, row);
  });
  return Array.from(seen.values()).filter(row => row.decision || row.comment.trim());
}
function remember() {
  const seen = new Map();
  cards().forEach(card => {
    const row = readCard(card);
    if (!seen.has(row.model)) seen.set(row.model, row);
  });
  localStorage.setItem(STORAGE_KEY, JSON.stringify(Array.from(seen.values())));
  document.getElementById("save-count").textContent = reviewedRows().length + " with a decision or comment";
}
function applyRows(rows) {
  const byModel = new Map((rows || []).map(row => [row.model, row]));
  cards().forEach(card => {
    const saved = byModel.get(card.dataset.model);
    if (!saved) return;
    copyTo(card, saved.decision || "", saved.comment || "");
  });
  remember();
}
function csvEscape(value) {
  const text = String(value == null ? "" : value);
  if (text.includes('"') || text.includes(",") || text.includes("\\n")) return '"' + text.replaceAll('"', '""') + '"';
  return text;
}
function download(rows) {
  const header = ["model", "model_id", "current_toe", "current_sub_category", "split", "decision", "comment"];
  const lines = [header.join(",")].concat(rows.map(row => header.map(key => csvEscape(row[key])).join(",")));
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], {type: "text/csv"}));
  link.download = "decisions.csv";
  link.click();
}
function reviewEndpoint() {
  return location.protocol === "file:" ? "http://127.0.0.1:8765" : "";
}
function reviewedFrom(rows) {
  return (rows || []).filter(row => row && (row.decision || String(row.comment || "").trim()));
}
let saving = false;
let dirty = false;
let saveTimer = 0;
async function saveDecisions(options) {
  const downloadOnFailure = Boolean(options && options.downloadOnFailure);
  dirty = true;
  if (saving) return;
  saving = true;
  const status = document.getElementById("save-status");
  try {
    while (dirty) {
      dirty = false;
      const rows = reviewedRows();
      remember();
      const response = await fetch(reviewEndpoint() + "/decisions", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({rows}),
        keepalive: true
      });
      if (!response.ok) throw new Error("save failed");
      const body = await response.json();
      status.textContent = "Saved " + body.rows + " rows to decisions.csv and decisions.txt";
    }
  } catch (error) {
    if (downloadOnFailure) {
      download(reviewedRows());
      status.textContent = "Downloaded decisions.csv. If this page was opened as a file, move that download into the toe_label_review folder.";
    } else {
      status.textContent = "Not saved yet. Keep this page open.";
    }
  } finally {
    saving = false;
  }
}
function scheduleSave() {
  remember();
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => saveDecisions(), 400);
}
document.addEventListener("change", event => {
  const card = event.target.closest("article.card");
  if (!card || !event.target.classList.contains("decision")) return;
  const row = readCard(card);
  siblings(row.model).forEach(other => copyTo(other, row.decision, row.comment));
  scheduleSave();
});
document.addEventListener("input", event => {
  const card = event.target.closest("article.card");
  if (!card || !event.target.classList.contains("comment")) return;
  const row = readCard(card);
  siblings(row.model).forEach(other => copyTo(other, row.decision, row.comment));
  scheduleSave();
});
window.addEventListener("pagehide", () => saveDecisions());
document.getElementById("save-decisions").addEventListener("click", () => saveDecisions({downloadOnFailure: true}));
async function loadSaved() {
  let serverRows = [];
  try {
    const response = await fetch(reviewEndpoint() + "/decisions.json", {cache: "no-store"});
    if (response.ok) serverRows = await response.json();
  } catch (error) {}
  let localRows = [];
  try { localRows = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]"); } catch (error) {}
  if (reviewedFrom(serverRows).length) {
    applyRows(serverRows);
    return;
  }
  if (reviewedFrom(localRows).length) {
    applyRows(localRows);
    await saveDecisions();
    return;
  }
  remember();
}
loadSaved();
</script>
"""


def style_code(model: str) -> str:
    match = STYLE_RE.match(str(model or "").strip())
    return match.group(1) if match else str(model or "").strip()


def _stored(row: dict[str, Any] | None, field: str) -> str | None:
    if row is None:
        return None
    value = row.get(field)
    if value is None:
        return None
    return str(value)


def confirmation_report(models: list[dict[str, Any]], sources: dict[str, str]) -> dict[str, Any]:
    """Compare the approved corrections with the labels in this manifest and the stored source."""
    by_model = {str(row.get("model") or ""): row for row in models}
    checks = []
    for spec in APPROVED_CHECKS:
        code = spec["model"]
        row = by_model.get(code)
        stored = _stored(row, spec["field"])
        expected_source = spec.get("source")
        stored_source = None if expected_source is None else str(sources.get(code) or "").strip().lower()
        ok = row is not None and stored == spec["expected"]
        if expected_source is not None:
            ok = ok and stored_source == expected_source
        also = spec.get("also")
        also_stored = None
        if also is not None:
            also_stored = _stored(row, also[0])
            ok = ok and also_stored == also[1]
        check = {
            "model": code,
            "ok": ok,
            "field": spec["field"],
            "expected": spec["expected"],
            "stored": stored,
        }
        if expected_source is not None:
            check["expected_source"] = expected_source
            check["stored_source"] = None if row is None else stored_source
        if also is not None:
            check["also_field"] = also[0]
            check["also_expected"] = also[1]
            check["also_stored"] = also_stored
        if not ok:
            check["discrepancy"] = _discrepancy(spec, row, stored, stored_source, also_stored)
        checks.append(check)
    pending = []
    for code in PENDING_MODELS:
        row = by_model.get(code)
        if row is None:
            pending.append({"model": code, "missing": True})
            continue
        pending.append(
            {
                "model": code,
                "toe_shape": row.get("toe_shape"),
                "sub_category": row.get("sub_category"),
                "category": row.get("category"),
                "split": row.get("split"),
            }
        )
    return {"checks": checks, "pending": pending}


def _discrepancy(
    spec: dict[str, Any],
    row: dict[str, Any] | None,
    stored: str | None,
    stored_source: str | None,
    also_stored: str | None,
) -> str:
    code = spec["model"]
    if row is None:
        return f"{code} is missing from this manifest."
    problems = []
    if stored != spec["expected"]:
        problems.append(f"{spec['field']} is {stored or 'blank'}, not {spec['expected']}")
    if spec.get("source") and stored_source != spec["source"]:
        problems.append(f"toe_shape_source is {stored_source or 'blank'}, not {spec['source']}")
    also = spec.get("also")
    if also is not None and also_stored != also[1]:
        problems.append(f"{also[0]} is {also_stored or 'blank'}, not {also[1]}")
    if not problems:
        problems.append("does not match the approved correction")
    return f"{code}: " + "; ".join(problems) + "."


def confirmation_note(report: dict[str, Any]) -> str:
    sentences = []
    for check in report["checks"]:
        if check["ok"]:
            sentence = f"{check['model']} {check['field']} is {check['stored']}"
            if check.get("expected_source"):
                sentence += f" and toe_shape_source is {check['stored_source']}"
            sentences.append(sentence + ".")
            continue
        sentences.append(f"Discrepancy: {check['discrepancy']}")
    pending_bits = []
    for row in report["pending"]:
        if row.get("missing"):
            pending_bits.append(f"{row['model']} is missing from this manifest")
        else:
            pending_bits.append(f"{row['model']} toe {row.get('toe_shape')}")
    if pending_bits:
        sentences.append("Still under review: " + ", ".join(pending_bits) + ".")
    return " ".join(sentences)


def verified_notes(report: dict[str, Any]) -> dict[str, str]:
    notes = {}
    for check in report["checks"]:
        if not check["ok"]:
            if check["stored"] is not None:
                notes[check["model"]] = "label discrepancy"
            continue
        if check.get("stored_source"):
            notes[check["model"]] = f"source {check['stored_source']}"
        else:
            notes[check["model"]] = f"stored {check['stored']}"
    return notes


def disagreeing_styles(models: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in models:
        if str(row.get("toe_shape") or "") not in {"round", "square", "pointed"}:
            continue
        grouped.setdefault(style_code(str(row.get("model") or "")), []).append(row)
    groups = []
    for rows in grouped.values():
        labels = {str(row.get("toe_shape")) for row in rows}
        if len(rows) > 1 and len(labels) > 1:
            groups.append(sorted(rows, key=lambda row: str(row.get("model"))))
    groups.sort(key=lambda rows: style_code(str(rows[0].get("model"))))
    return groups


def _primary_vector(
    model_id: int,
    views: list[str],
    embeddings: dict[tuple[int, str], ViewVector],
) -> tuple[str, np.ndarray] | None:
    present = set(views)
    for view in VIEW_ORDER:
        if view in present and (model_id, view) in embeddings:
            return view, embeddings[(model_id, view)].vector
    return None


def round_square_pairs(
    models: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], ViewVector],
    *,
    limit: int = PAIR_LIMIT,
) -> list[dict[str, Any]]:
    """Highest main-or-fallback cosine between a round model and a square model of another style."""
    rounds = []
    squares = []
    for row in models:
        toe = str(row.get("toe_shape") or "")
        if toe not in {"round", "square"}:
            continue
        found = _primary_vector(int(row["model_id"]), list(row.get("views") or []), embeddings)
        if found is None:
            continue
        view, vector = found
        item = {**row, "query_view": view, "vector": vector}
        (rounds if toe == "round" else squares).append(item)
    if not rounds or not squares:
        return []
    left = np.stack([item["vector"] for item in rounds])
    right = np.stack([item["vector"] for item in squares])
    scores = left @ right.T
    candidates = []
    for i, anchor in enumerate(rounds):
        for j, other in enumerate(squares):
            if style_code(str(anchor["model"])) == style_code(str(other["model"])):
                continue
            candidates.append((float(scores[i, j]), anchor, other))
    candidates.sort(key=lambda item: (-item[0], str(item[1]["model"]), str(item[2]["model"])))
    chosen = []
    for score, anchor, other in candidates[:limit]:
        chosen.append(
            {
                "score": round(score, 6),
                "round": _public_model(anchor),
                "square": _public_model(other),
                "round_view": anchor["query_view"],
                "square_view": other["query_view"],
            }
        )
    return chosen


def _public_model(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_id": int(row["model_id"]),
        "model": str(row.get("model") or ""),
        "category": row.get("category"),
        "sub_category": row.get("sub_category"),
        "toe_shape": row.get("toe_shape"),
        "split": row.get("split"),
        "views": list(row.get("views") or []),
    }


def image_url(model: str, view: str, embeddings: dict[tuple[int, str], ViewVector], model_id: int) -> str:
    item = embeddings.get((model_id, view))
    if item is not None:
        return item.url
    return catalog_image_url(model, view)


def render_html(
    *,
    confirmed_note: str,
    named: list[dict[str, Any]],
    groups: list[list[dict[str, Any]]],
    pairs: list[dict[str, Any]],
    embeddings: dict[tuple[int, str], ViewVector],
    verified: dict[str, str] | None = None,
) -> str:
    def photos(row: dict[str, Any]) -> str:
        model_id = int(row["model_id"])
        code = str(row["model"])
        wanted = [view for view in ("main", "pers", "side", "det") if view in set(row.get("views") or [])]
        if not wanted:
            wanted = ["main"]
        tags = []
        for view in wanted:
            url = image_url(code, view, embeddings, model_id)
            tags.append(
                f'<figure><img src="{html.escape(url, quote=True)}" alt="{html.escape(code)} {view}">'
                f"<figcaption>{html.escape(view)}</figcaption></figure>"
            )
        return "".join(tags)

    def card(row: dict[str, Any], extra: str = "") -> str:
        code = str(row.get("model") or "")
        note = (verified or {}).get(code, "")
        options = ['<option value="">not reviewed</option>']
        labels = {
            "keep": "keep current",
            "round": "change to round",
            "square": "change to square",
            "pointed": "change to pointed",
            "unsure": "unsure",
        }
        options.extend(
            f'<option value="{html.escape(value)}">{html.escape(label)}</option>' for value, label in labels.items()
        )
        return (
            f'<article class="card" data-model="{html.escape(code, quote=True)}"'
            f' data-model-id="{html.escape(str(row.get("model_id") or ""), quote=True)}"'
            f' data-toe="{html.escape(str(row.get("toe_shape") or ""), quote=True)}"'
            f' data-sub-category="{html.escape(str(row.get("sub_category") or ""), quote=True)}"'
            f' data-split="{html.escape(str(row.get("split") or ""), quote=True)}">'
            f"<h3>{html.escape(code)}</h3>"
            f"<p>toe {html.escape(str(row.get('toe_shape') or ''))} · "
            f"{html.escape(str(row.get('sub_category') or ''))} · "
            f"split {html.escape(str(row.get('split') or ''))} {html.escape(note)} {extra}</p>"
            f'<div class="photos">{photos(row)}</div>'
            f'<label>Decision <select class="decision">{"".join(options)}</select></label>'
            '<label>Comment <textarea class="comment" rows="2"></textarea></label>'
            "</article>"
        )

    group_html = []
    for rows in groups:
        code = style_code(str(rows[0].get("model")))
        labels = ", ".join(sorted({str(row.get("toe_shape")) for row in rows}))
        group_html.append(
            f"<section><h2>Style {html.escape(code)} · {html.escape(labels)}</h2>"
            f'<div class="row">{"".join(card(row) for row in rows)}</div></section>'
        )
    pair_html = []
    for pair in pairs:
        pair_html.append(
            "<section>"
            f"<h2>cosine {pair['score']:.3f}</h2>"
            '<div class="row">'
            f"{card(pair['round'], extra='compared on ' + pair['round_view'])}"
            f"{card(pair['square'], extra='compared on ' + pair['square_view'])}"
            "</div></section>"
        )
    named_html = "".join(card(row) for row in named)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Toe label review</title>
<style>
body {{ font-family: Georgia, serif; margin: 0; background: #f7f5f2; color: #1c1c1c; padding-bottom: 72px; }}
header, section {{ padding: 16px 24px; }}
.criteria {{ background: #fff; }}
.row {{ display: flex; flex-wrap: wrap; gap: 16px; }}
.card {{ background: #fff; padding: 12px; width: min(100%, 420px); }}
.card label {{ display: block; margin-top: 8px; }}
.card select, .card textarea {{ width: 100%; box-sizing: border-box; font: inherit; }}
.photos {{ display: flex; gap: 8px; flex-wrap: wrap; }}
img {{ width: 160px; height: 160px; object-fit: contain; background: #eee; }}
figure {{ margin: 0; }}
#save-bar {{ position: fixed; left: 0; right: 0; bottom: 0; display: flex; gap: 16px; align-items: center; padding: 12px 24px; background: #fff; border-top: 1px solid #ddd; }}
</style>
</head>
<body>
<header>
<h1>Toe label review</h1>
<p>{html.escape(confirmed_note)}</p>
<p>Each decision and comment is written to decisions.csv and decisions.txt as you go, and again when the page closes. Wait until the bar says Saved before you close it.</p>
</header>
<section class="criteria"><h2>Round versus soft square</h2><p>{html.escape(CRITERIA)}</p>
<p>Labels below are the current stored labels. A high cosine is not a correction.</p>
<p>{html.escape(STYLE_GROUP_NOTE)}</p>
<p>{html.escape(SIMILARITY_NOTE)}</p></section>
<section><h2>Named cases</h2><div class="row">{named_html}</div></section>
<h2 style="padding-left:24px">Same numeric prefix, different toe labels</h2>
<p style="padding-left:24px">{html.escape(STYLE_GROUP_NOTE)}</p>
{''.join(group_html)}
<h2 style="padding-left:24px">Similar round and square shoes from different prefixes</h2>
<p style="padding-left:24px">{html.escape(SIMILARITY_NOTE)}</p>
{''.join(pair_html)}
<div id="save-bar">
<button type="button" id="save-decisions">Save decisions</button>
<span id="save-count"></span>
<span id="save-status"></span>
</div>
{REVIEW_SCRIPT}
</body>
</html>
"""


def load_toe_sources() -> dict[str, str]:
    """Read the stored toe-shape source for every model. Unfiltered select is the allowed read."""
    from data.config import load_dotenv
    from data.db_client import DbApiClient

    load_dotenv()
    rows = DbApiClient().select("models", fields=["model", "toe_shape_source"], order_by="id ASC")
    return {str(row.get("model") or ""): str(row.get("toe_shape_source") or "") for row in rows}


def normalize_decisions(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Keep one reviewed row per model. A blank decision with no comment is dropped."""
    cleaned: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        model = str(row.get("model") or "").strip()
        decision = str(row.get("decision") or "").strip().lower()
        comment = " ".join(str(row.get("comment") or "").split())
        if not model or model in seen:
            continue
        if decision not in DECISIONS:
            if decision:
                raise ValueError(f"unknown decision for {model}")
            if not comment:
                continue
        seen.add(model)
        cleaned.append(
            {
                "model": model,
                "model_id": str(row.get("model_id") or ""),
                "current_toe": str(row.get("current_toe") or ""),
                "current_sub_category": str(row.get("current_sub_category") or ""),
                "split": str(row.get("split") or ""),
                "decision": decision,
                "comment": comment,
            }
        )
    cleaned.sort(key=lambda item: item["model"])
    return cleaned


def render_decisions_csv(rows: list[dict[str, str]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(DECISION_FIELDS), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def render_decisions_txt(rows: list[dict[str, str]]) -> str:
    lines = ["model\tdecision\tcurrent_toe\tcurrent_sub_category\tsplit\tcomment"]
    for row in rows:
        lines.append(
            "\t".join(
                [
                    row["model"],
                    row["decision"],
                    row["current_toe"],
                    row["current_sub_category"],
                    row["split"],
                    row["comment"],
                ]
            )
        )
    return "\n".join(lines) + "\n"


def write_decisions(out_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    cleaned = normalize_decisions(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "decisions.csv"
    txt_path = out_dir / "decisions.txt"
    json_path = out_dir / "decisions.json"
    csv_path.write_text(render_decisions_csv(cleaned), encoding="utf-8", newline="\n")
    txt_path.write_text(render_decisions_txt(cleaned), encoding="utf-8", newline="\n")
    json_path.write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")
    return {"rows": len(cleaned), "csv": str(csv_path), "txt": str(txt_path)}


def serve_review(out_dir: Path, port: int = REVIEW_PORT) -> None:
    """Serve the review and write decisions into that same folder."""
    root = out_dir.resolve()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802 - stdlib handler name
            self._send(204, b"", "text/plain")

        def _known(self, name: str) -> Path | None:
            path = (root / name).resolve()
            if path.parent != root or not path.is_file():
                return None
            return path

        def do_GET(self) -> None:  # noqa: N802 - stdlib handler name
            route = self.path.split("?", 1)[0]
            name = {"/": "review.html", "/review.html": "review.html", "/decisions.json": "decisions.json"}.get(route)
            if name is None:
                self._send(404, b"not found", "text/plain; charset=utf-8")
                return
            path = self._known(name)
            if path is None:
                body = b"[]" if name == "decisions.json" else b"review.html is missing"
                status = 200 if name == "decisions.json" else 404
                content = "application/json" if name == "decisions.json" else "text/plain; charset=utf-8"
                self._send(status, body, content)
                return
            content = "text/html; charset=utf-8" if name.endswith(".html") else "application/json"
            self._send(200, path.read_bytes(), content)

        def do_POST(self) -> None:  # noqa: N802 - stdlib handler name
            if self.path.split("?", 1)[0] != "/decisions":
                self._send(404, b"not found", "text/plain; charset=utf-8")
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > 2_000_000:
                self._send(413, b"too large", "text/plain; charset=utf-8")
                return
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                result = write_decisions(root, list(payload.get("rows") or []))
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                self._send(400, str(exc).encode("utf-8"), "text/plain; charset=utf-8")
                return
            self._send(200, json.dumps(result).encode("utf-8"), "application/json")

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"http://127.0.0.1:{port}/", flush=True)
    server.serve_forever()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the toe-label visual review")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--pairs", type=int, default=PAIR_LIMIT)
    parser.add_argument("--serve", action="store_true", help="Serve the review and save decisions beside it")
    parser.add_argument("--port", type=int, default=REVIEW_PORT)
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    manifest_path = args.manifest or latest_manifest()
    models = load_jsonl(manifest_path)
    from embeddings.catalog_index import load_catalog_rows

    embeddings: dict[tuple[int, str], ViewVector] = {}
    for row in load_catalog_rows(refresh=False):
        if row.model_id is None:
            continue
        url = row.source_url or catalog_image_url(row.model, row.image_type)
        embeddings[(int(row.model_id), row.image_type)] = ViewVector(normalize(row.embedding), url)
    by_model = {str(row.get("model")): row for row in models}
    named = [by_model[code] for code in CHECK_MODELS if code in by_model]
    groups = disagreeing_styles(models)
    pairs = round_square_pairs(models, embeddings, limit=int(args.pairs))
    report = confirmation_report(models, load_toe_sources())
    note = confirmation_note(report)
    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "manifest": str(manifest_path),
        "criteria": CRITERIA,
        "style_grouping": STYLE_GROUP_NOTE,
        "similarity": SIMILARITY_NOTE,
        "confirmations": report["checks"],
        "pending_review": report["pending"],
        "named": [_public_model(row) for row in named],
        "style_groups": [[_public_model(row) for row in rows] for rows in groups],
        "round_square_pairs": pairs,
    }
    (args.out / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (args.out / "review.html").write_text(
        render_html(
            confirmed_note=note,
            named=named,
            groups=groups,
            pairs=pairs,
            embeddings=embeddings,
            verified=verified_notes(report),
        ),
        encoding="utf-8",
    )
    return {
        "out": str(args.out),
        "style_groups": len(groups),
        "pairs": len(pairs),
        "named": [row.get("model") for row in named],
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.serve:
        if not (args.out / "review.html").exists():
            run(argv)
        serve_review(args.out, args.port)
        return 0
    print(json.dumps(run(argv), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
