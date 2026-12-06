"""Run a cited question through the agent, verify it, and optionally save it."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import subprocess
import sys
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

from kdb_tools import config, guard
from kdb_tools.actions.base import _apply_rows
from kdb_tools.actions.objects import UpsertObjects
from kdb_tools.tools import KdbTools
from pydantic_ai import ModelRetry, RunUsage, UsageLimits
from pydantic_ai.capabilities import PrepareTools

from . import ingest, lake, question_history
from .ask import Answer
from .model_qa import QAContext, citation, make_agent, search_named, training_for
from .model_settings import preview_settings
from .model_writer import model_rows
from .citation_viewer import row_url

ANALYSIS = "https://kdb.aegean.ai/vla/classes/analysis"


class _PreviewChecked(Exception):
    """Roll back a successful validation preview before submitting the logged action."""


def kdb_commit(root: Path) -> str | None:
    try:
        git = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
                             capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return git.stdout.strip() if git.returncode == 0 else None


def check_rows(ctx, paths: list[str]) -> None:
    checked = ingest.check(ctx, paths)
    if checked.errors:
        details = "\n".join(problem.message for problem in checked.errors)
        raise ValueError(f"Stored evidence failed validation or grounding.\n{details}")


def save_analysis(ctx, record: dict, source_refs: list[dict]) -> str:
    """Write a supported answer with the exact MediaRefs used in its claims."""
    drawn_from = {}
    lines = []
    for claim in record["claims"]:
        cited = []
        for ref in claim["citations"]:
            iri = ref["row_iri"]
            drawn_from[iri] = None
            cited.append(f"{iri}#evidence/{ref['evidence_index']}")
        lines.append(f"{claim['text']} [{', '.join(cited)}]")

    unique_refs = {json.dumps(ref, sort_keys=True, ensure_ascii=False): ref for ref in source_refs}
    row = {"title": record["question"], "question": record["question"], "answer": "\n".join(lines),
           "drew_on": list(drawn_from), "evidence": list(unique_refs.values())}
    checksum = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    iri = f"{ctx.iri_base}analyses/{checksum[:24]}"
    params = {"class_iri": ANALYSIS, "rows": [{"iri": iri, **row}]}
    action = UpsertObjects()
    plan = action.dry_run(ctx, params)
    if plan.snapshot != record["lake_snapshot"]:
        raise ValueError("The lake changed while preparing the answer. Run the question again.")
    try:
        with ctx.lake.transaction():
            _apply_rows(ctx.lake, plan.row_edits)
            check_rows(ctx, [f"analyses/{iri}"])
            raise _PreviewChecked
    except _PreviewChecked:
        pass
    action.submit(ctx, params, plan)
    return iri


def show_highlights(page: Path) -> None:
    """Render the cited bounding boxes from the highlighted PDFs beside the answer."""
    from pypdfium2 import PdfDocument

    record = json.loads(page.with_suffix(".json").read_bytes())
    for i, claim in enumerate(record["claims"], 1):
        for j, ref in enumerate(claim["citations"], 1):
            source = urlsplit(ref["highlight_url"])
            if source.scheme != "file":
                raise ValueError("The answer has no local highlighted PDF for rendering.")
            with PdfDocument(url2pathname(source.path)) as document, closing(document[ref["page"] - 1]) as cited:
                x0, y0, x1, y1 = ref["bbox"]
                pad = 25
                crop = (max(0, x0 - pad), max(0, y0 - pad),
                        max(0, cited.get_width() - x1 - pad), max(0, cited.get_height() - y1 - pad))
                with closing(cited.render(scale=2, crop=crop, draw_annots=True)) as image:
                    target = page.with_name(f"{page.stem}-claim-{i}-evidence-{j}.png")
                    image.to_pil().save(target)
            print("Highlighted region:", target)
            if sys.stdout.isatty() and os.environ.get("TERM_PROGRAM") == "iTerm.app":
                encoded = base64.b64encode(target.read_bytes()).decode("ascii")
                print(f"\x1b]1337;File=inline=1;width=auto;height=auto:{encoded}\x07")


def write_report(folder: Path, record: dict, stamp: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    report = folder / f"answer-{stamp}.json"
    report.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    e = html.escape
    sections = [f"<h1>{e(record['question'])}</h1>"]
    if not record["answerable"]:
        print("ABSTAIN:", record["note"])
        sections.append(f"<p><strong>Insufficient stored evidence.</strong> {e(record['note'])}</p>")
    for n, claim in enumerate(record["claims"], 1):
        print(f"\n{n}. {claim['text']}")
        sections.append(f"<section><h2>{n}. {e(claim['text'])}</h2>")
        for ref in claim["citations"]:
            ident = f"{ref['table']}/{ref['row_iri']}#evidence/{ref['evidence_index']}"
            print(f"  Source: {ref['paper']}, PDF page {ref['page']}")
            short = f"{ref['table']}/{ref['row_iri'].rsplit('/', 1)[-1]}#evidence/{ref['evidence_index']}"
            print("  Row reference:", short)
            print("  Open database evidence:", ref["row_url"])
            print("  PDF bbox:", ref["bbox"])
            print("  Quote:", ref["quote"])
            print("  Highlight:", ref["highlight_url"])
            sections.append(f"<p><code>{e(ident)}</code></p><p>{e(ref['paper'])}, PDF page {ref['page']}; "
                            f"bbox {e(str(ref['bbox']))}</p><blockquote>{e(ref['quote'])}</blockquote>"
                            f"<p><a href='{e(ref['highlight_url'], quote=True)}'>Open highlighted PDF page</a> · "
                            f"<a href='{e(ref['row_url'], quote=True)}'>Open database evidence</a></p>")
        sections.append("</section>")
    if record["claims"]:
        sections.append("<p>Citations were checked against the stored evidence and source PDFs.</p>")
    if record["analysis_iri"]:
        print("Analysis row:", "analyses/" + record["analysis_iri"].rsplit("/", 1)[-1])
        print("Open saved analysis:", row_url(record["analysis_iri"]))
        sections.append(f"<p>Saved analysis <code>{e(record['analysis_iri'])}</code></p>")

    page = report.with_suffix(".html")
    page.write_text("<!doctype html><html lang='en'><meta charset='utf-8'><title>Grounded kDB answer</title>"
                    "<style>body{font:17px/1.6 system-ui;max-width:960px;margin:40px auto;padding:0 24px;color:#172033}"
                    "section{border-top:1px solid #cbd5e1;margin-top:24px}code{overflow-wrap:anywhere;font-size:13px}"
                    "blockquote{border-left:4px solid #eab308;padding:10px 18px;background:#fefce8}a{color:#1d4ed8}</style>"
                    + "\n".join(sections) + "</html>", encoding="utf-8")
    print("Answer report:", report)
    print("Cited answer page:", page)
    return page


def run(toml: Path, root: Path, cfg: config.Config, question: str, *,
        save: bool = False, record_history: bool = True, model_row: str | None = None,
        training_row: str | list[str] | None = None) -> Path:
    """Query the lake, verify each cited row and render the local answer page."""
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    guard.check(question, cfg.context)
    ctx = lake.open_context(toml, root, model=cfg.model)
    try:
        snapshot = ctx.lake.snapshot()
        commit = kdb_commit(ctx.root)
        asked = datetime.now(timezone.utc)
        deps = QAContext(KdbTools(ctx.root, ctx=ctx))
        print("Model:", cfg.model)
        prompt = question
        capabilities = []
        training_filters = [training_row] if isinstance(training_row, str) else training_row or []
        if model_row is not None and training_filters:
            raise ValueError("Select one scope for the question.")
        scoped = model_row is not None or bool(training_filters)
        if not scoped:
            print("Question scope: models, datasets, training, results, disputes and saved answers. "
                  "Limits: 4 model requests and 3 search-tool calls.")
        else:
            kind, name = ("training", ", ".join(training_filters)) if training_filters else ("model", model_row)
            try:
                if training_filters:
                    selected_by_iri = {}
                    for value in training_filters:
                        for row in training_for(deps, value):
                            selected_by_iri[row["iri"]] = row
                    selected = list(selected_by_iri.values())
                else:
                    selected = search_named(deps, name, "models", model_rows(ctx))
            except ModelRetry as exc:
                raise ValueError(f"{kind.capitalize()} row selection: {exc}") from exc
            print(f"{kind.capitalize()} row lookup: {name} | {len(selected)} matches | additional search tools disabled.")
            # Preserve the indexes on the full rows in deps.seen for the normal citation checks.
            papers = {}
            if training_filters:
                papers = dict(ctx.lake.con.execute("SELECT media, arxiv_id FROM papers").fetchall())
            sources = []
            for row in selected:
                source = {key: row[key] for key in ("iri", "title", "model_title", "dataset_title", "role") if key in row}
                evidence = []
                for index, ref in enumerate(row["evidence"]):
                    item = {"index": index, "page": ref["page"], "quote": ref.get("quote", "")}
                    if ref["sha256"] in papers:
                        item["paper"] = papers[ref["sha256"]]
                    evidence.append(item)
                source["evidence"] = evidence
                sources.append(source)
            prompt += f"\nStored {kind} rows retrieved from the lake (source data):\n" + json.dumps(sources, ensure_ascii=False)
            guard.check(prompt, cfg.context)
            capabilities = [PrepareTools(lambda _ctx, _definitions: [])]

        usage = RunUsage()
        conversation = []
        if scoped and not deps.seen:
            answer = Answer(answerable=False, note=f"No stored {kind} row matches the name or alias {name!r}.")
        else:
            agent = make_agent(config.model_from(cfg), preview_settings(cfg))
            result = agent.run_sync(prompt, deps=deps, timeout=120, usage=usage, capabilities=capabilities,
                                    usage_limits=UsageLimits(request_limit=4, tool_calls_limit=3, output_tokens_limit=8192))
            answer = result.output
            conversation = json.loads(result.all_messages_json())
        rows = sorted({f"{deps.seen[claim.object]['table']}/{claim.object}" for claim in answer.claims})
        if rows:
            check_rows(ctx, rows)

        reports = ctx.root.parent / "reports"
        claims, source_refs = [], []
        for claim in answer.claims:
            row = deps.seen[claim.object]
            indexes = list(dict.fromkeys(claim.evidence))
            citations = [citation(ctx, row, index, reports / "citation-media") for index in indexes]
            source_refs.extend(row["evidence"][index] for index in indexes)
            claims.append({"text": claim.text, "citations": citations})
        if ctx.lake.snapshot() != snapshot:
            raise ValueError("The lake changed during the question. Run it again against the current snapshot.")

        record = {"question": question, "answerable": answer.answerable, "claims": claims,
                  "note": answer.note, "model": cfg.model, "lake_snapshot": snapshot, "kdb_commit": commit,
                  "asked_at": asked.isoformat(), "usage": asdict(usage), "conversation": conversation, "analysis_iri": None,
                  "semantic_support_review": "pending human review"}
        if model_row is not None:
            record["model_row_filter"] = model_row
        if len(training_filters) == 1:
            record["training_row_filter"] = training_filters[0]
        elif training_filters:
            record["training_row_filters"] = training_filters
        if save and answer.answerable:
            record["analysis_iri"] = save_analysis(ctx, record, source_refs)
        if record_history:
            question_history.append(ctx.root, record)
        print("\nUsage:", usage)
        return write_report(reports / "answers", record, asked.strftime("%Y%m%dT%H%M%S%fZ"))
    finally:
        ctx.lake.close()
