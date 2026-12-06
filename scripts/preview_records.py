"""Preview dataset/training or result candidates. No database writes or annotation creation.

Example: uv run python scripts/preview_records.py kdb/papers/2406.09246.pdf --pages 4 5 --focus datasets --run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tomllib
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from kdb_tools import config, guard
from kdbagent.oft_table import OFT_PAGES, OFT_PDF, preview_openvla_oft_table
from kdbagent.record_extraction import (INSTRUCTIONS, DatasetBatch, ResultBatch, candidate_review,
    locate_evidence, make_chunk, make_record_agent, term_catalog)
from kdbagent.table_results import OPENVLA_PDF, PAGES as OPENVLA_TABLE_PAGES, preview_openvla_table
from pydantic_ai import UsageLimits, capture_run_messages
from pydantic_ai.messages import ModelRequest, RetryPromptPart
from preview_extraction import allowed_endpoint, preview_settings, safe_text


def input_pdf(project: Path, pdf: Path) -> Path:
    pdf = pdf.resolve()
    if pdf.parent != (project / "kdb" / "papers").resolve() or pdf.suffix.lower() != ".pdf":
        raise ValueError("Choose a PDF directly inside this project's kdb/papers folder")
    if pdf.stem.startswith("2510.13626"):
        raise ValueError("Keep the held-out paper for the later submission")
    manifest = project / "paper_manifest.json"
    if manifest.exists():
        entries = json.loads(manifest.read_text(encoding="utf-8"))
        entries = entries.get("papers", []) if isinstance(entries, dict) else entries
        if not isinstance(entries, list):
            raise ValueError("paper_manifest.json must contain a list of papers")
        if any(str(entry.get("arxiv_id")) == pdf.stem and entry.get("ingest_last")
               for entry in entries if isinstance(entry, dict)):
            raise ValueError("The manifest marks this as a held-out paper; do not preview it yet")
    if not pdf.is_file():
        raise ValueError(f"PDF not found: {pdf.name}")
    return pdf


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--pages", nargs="+", type=int, required=True)
    parser.add_argument("--focus", choices=("datasets", "results"), default="datasets")
    parser.add_argument("--config", type=Path, default=Path("kdb.toml"))
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    key, messages = "", []
    try:
        project = args.config.resolve().parent
        pdf = input_pdf(project, args.pdf)
        catalog = term_catalog(project / "kdb")
        if args.focus == "results" and pdf.name == OPENVLA_PDF and tuple(args.pages) == OPENVLA_TABLE_PAGES:
            return preview_openvla_table(project, pdf, catalog, save=args.run)
        if args.focus == "results" and pdf.name == OFT_PDF and tuple(args.pages) == OFT_PAGES:
            return preview_openvla_oft_table(project, pdf, catalog, save=args.run)
        chunk, prompt = make_chunk(pdf, args.pages, args.focus, catalog)
        # A no-network plan works even before the terminal's API key is restored.
        raw = tomllib.loads(args.config.read_text(encoding="utf-8-sig"))
        plan_config = config.Config(**{k: raw[k] for k in ("base_url", "model", "context", "reasoning_effort") if k in raw})
        if "api_key" in raw or str(raw.get("api_key_env", "")).startswith("sk-"):
            raise ValueError("The TOML must name an environment variable, not contain an API key")
        if not allowed_endpoint(plan_config):
            raise ValueError("Use an explicit OpenRouter :free model or localhost endpoint")
        output_type = DatasetBatch if args.focus == "datasets" else ResultBatch
        guard.check(INSTRUCTIONS + prompt + json.dumps(output_type.model_json_schema()), plan_config.context)
        source_sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
        print("Records preview version: 1", flush=True)
        print("Model:", plan_config.model, flush=True)
        print("Paper:", pdf.name, "| PDF pages:", ", ".join(map(str, chunk.pages)), flush=True)
        print("Focus:", args.focus, "| ontology terms loaded:", len(catalog), flush=True)
        print("No lake is opened. No media registered. No annotations or database rows written.", flush=True)
        if not args.run:
            print("PLAN OK: local PDF, pages, ontology, endpoint and approximate context checked.")
            print("Model requests: 0. Add --run to produce a review report.")
            return 0
        cfg = config.load(args.config)
        key = cfg.api_key
        if cfg.base_url.rstrip("/") == "https://openrouter.ai/api/v1" and cfg.api_key == "local":
            raise ValueError("Load OPENROUTER_API_KEY in this terminal before --run")
        settings = preview_settings(cfg)
        agent = make_record_agent(config.model_from(cfg), args.focus, catalog, settings)
        print("At most 3 model requests; 4096 output tokens/request; 8192 output tokens/run.", flush=True)
        with capture_run_messages() as messages:
            result = agent.run_sync(prompt, deps=chunk, timeout=120,
                usage_limits=UsageLimits(request_limit=3, output_tokens_limit=8192))
        if hashlib.sha256(pdf.read_bytes()).hexdigest() != source_sha:
            raise ValueError("The source PDF changed during extraction; no success report was saved")
        batch = result.output
        located = locate_evidence(batch, chunk, source_sha)
        review = candidate_review(batch)
        stamp = datetime.now(timezone.utc)
        report = {"records_preview_version": 1, "created_utc": stamp.isoformat(), "focus": args.focus,
                  "model": cfg.model, "base_url": cfg.base_url, "settings": settings,
                  "context_cap": cfg.context, "pdf": pdf.relative_to(project).as_posix(),
                  "pdf_sha256": source_sha, "pages": chunk.pages, "pdf_text_settings": {"x_tolerance": 1},
                  "prompt": prompt, "term_catalog": catalog, "records": batch.model_dump(mode="json"),
                  "located_evidence": located, "review": review, "usage": asdict(result.usage),
                  "quote_location_check": "passed", "semantic_support_review": "pending human review",
                  "entity_resolution": "not performed", "action_dry_run": False, "ingested": False}
        folder = project / "reports" / "records-preview"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{pdf.stem}-{args.focus}-{stamp.strftime('%Y%m%dT%H%M%S%fZ')}.json"
        with path.open("x", encoding="utf-8") as target:
            json.dump(report, target, ensure_ascii=False, indent=2, allow_nan=False)
            target.write("\n")
        print(f"PREVIEW VALIDATED: {len(review)} candidate records; {len(located)} quoted evidence references located.")
        print(json.dumps(batch.model_dump(mode="json"), indent=2, ensure_ascii=False))
        for item in review:
            print("\nREVIEW:", item["record"], "|", item["name"])
            for gap in item["missing_or_deferred"]:
                print("  MISSING/DEFERRED:", gap)
            if not item["missing_or_deferred"]:
                print("  No missing fields identified by this preview's checks; semantic and entity review still required.")
        if not review:
            print("NO CANDIDATES: an honest empty extraction; inspect the notes and choose appropriate pages.")
        if any(item["occurrences"] > 1 for item in located):
            print("Some quotes occur more than once. All candidate boxes are recorded; no occurrence was chosen automatically.")
        print("\nUsage:", result.usage)
        print("Report:", path)
        print("Review support and missing mappings before ingestion. This is not an UpsertObjects dry-run.")
        return 0
    except Exception as exc:
        print(f"FAIL ({type(exc).__name__}): {safe_text(exc, key)}")
        for message in messages:
            if isinstance(message, ModelRequest):
                for part in message.parts:
                    if isinstance(part, RetryPromptPart):
                        print("VALIDATION FEEDBACK:", safe_text(part.content, key))
        print("No ingestion was attempted.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
