"""The kdb command: lake init, ingest, ask, export and history.

kdb finds kdb.toml in the current folder or the nearest folder above it, and the kDB in the kdb
folder next to it, so you can run it from anywhere inside your project.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import webbrowser
from functools import partial
from pathlib import Path

import duckdb
from kdb_tools import config, guard
from kdb_tools.actions import Failed
from kdb_tools.export import ExportError, export
from pydantic_ai.exceptions import AgentRunError

from . import ingest, question, question_history
from . import lake as KL
from .model_settings import safe_text


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="kdb")
    p.add_argument("--config", type=Path, help="kdb.toml; default: the nearest one in or above this folder")
    p.add_argument("--kdb", type=Path, help="the kDB bundle; default: the kdb folder next to kdb.toml")
    sub = p.add_subparsers(dest="cmd", required=True)
    lake = sub.add_parser("lake", help="set up your lake").add_subparsers(dest="lake_cmd", required=True)
    init = lake.add_parser("init", help="make the lake, seed the ontologies and bind the tables")
    init.add_argument("--team", required=True, help="your team or student id, such as team-7; it goes into every IRI")
    i = sub.add_parser("ingest", help="add one paper to the lake")
    i.add_argument("pdf", type=Path)
    i.add_argument("--origin", help="where the PDF came from; default: its arXiv page")
    i.add_argument("--records", action="store_true", help="extract model, dataset and training records with an extraction cache")
    i.add_argument("--pages", nargs="+", type=int, help="PDF pages to read with --records, counted from 1")
    i.add_argument("--pages-per-chunk", type=int, default=2, help="pages per --records extraction chunk, from 1 to 3")
    i.add_argument("--max-requests", type=int, default=24, help="model request budget per --records run")
    i.add_argument("--defer-rejected-dataset-pages", action="store_true",
                   help="with --records, log a rejected single dataset page for review and continue with supported records")
    a = sub.add_parser("ask", help="answer a question from the lake")
    a.add_argument("question")
    scope = a.add_mutually_exclusive_group()
    scope.add_argument("--model-row", metavar="NAME", help="answer from stored model descriptions matching this name or alias")
    scope.add_argument("--training-row", metavar="NAME_OR_IRI", action="append",
                       help="answer from a model, dataset or exact training link IRI. Repeat to include multiple links")
    a.add_argument("--show", action="store_true", help="show each cited region with its highlight")
    a.add_argument("--save", action="store_true", help="file the answer back into the lake as an Analysis row")
    e = sub.add_parser("export", help="write the lake into a folder to submit, such as your shared Drive folder")
    e.add_argument("out", type=Path)
    history = sub.add_parser("history", help="list earlier questions, answers and citations")
    history.add_argument("--paper", metavar="ARXIV_ID", help="show answers citing this paper")
    viewer = sub.add_parser("serve", help="open local browser pages for database rows and highlighted sources")
    viewer.add_argument("--show", action="store_true", help="open the latest cited answer in the local viewer")
    args = p.parse_args(argv)
    toml = args.config or KL.find_config()
    root = args.kdb or toml.absolute().parent / "kdb"
    name = "lake init" if args.cmd == "lake" else args.cmd
    key = ""
    try:
        if args.cmd == "lake":
            for line in KL.init(toml, root, args.team):
                print(line)
            print(f"the lake of {args.team} is ready")
        elif args.cmd == "export":
            print(f"exported to {export(KL.lake_config(toml), root, args.out)}")
        elif args.cmd == "ingest":
            if args.pdf.name == "2510.13626.pdf":
                from . import libero_plus

                if args.pages or args.origin:
                    raise ValueError("Use the complete pinned LIBERO-Plus v3 PDF.")
                return libero_plus.run(toml, root, args.pdf)
            if args.records:
                from . import paper_ingest

                cfg = config.load(toml)
                key = cfg.api_key
                open_lake = partial(KL.catalog_session, toml, root, model=cfg.model)
                return paper_ingest.run_with_sessions(
                    open_lake, cfg, config.model_from(cfg), args.pdf, pages=args.pages,
                    size=args.pages_per_chunk, max_requests=args.max_requests,
                    defer_rejected_dataset_pages=args.defer_rejected_dataset_pages,
                )
            if args.pages:
                raise ValueError("Use --records when selecting extraction pages.")
            if args.defer_rejected_dataset_pages:
                raise ValueError("--defer-rejected-dataset-pages requires --records.")
            return _ingest(toml, root, args)
        elif args.cmd == "history":
            question_history.show(root, paper=args.paper)
        elif args.cmd == "serve":
            from .citation_viewer import serve

            serve(toml, root, show=args.show)
        else:
            cfg = config.load(toml)
            key = cfg.api_key
            page = question.run(toml, root, cfg, args.question, save=args.save, model_row=args.model_row,
                                training_row=args.training_row)
            if args.show:
                question.show_highlights(page)
                webbrowser.open(page.resolve().as_uri())
    except NotImplementedError as e:
        print(f"kdb {name}: not written yet: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        if Path(e.filename or "") != toml:
            raise
        print(f"kdb {name}: there is no {toml}; copy kdb.toml.example to kdb.toml", file=sys.stderr)
        return 1
    except AgentRunError as e:  # the model gave up, ran out of retries or hit a usage limit
        print(f"kdb {name}: the model run failed: {safe_text(e, key)}", file=sys.stderr)
        return 1
    except (KL.LakeError, ExportError, Failed, guard.PromptTooLong, duckdb.Error, sqlite3.Error, OSError, ValueError) as e:
        print(f"kdb {name}: {safe_text(e, key)}", file=sys.stderr)
        return 1
    return 0


def _ingest(toml: Path, root: Path, args) -> int:
    cfg = config.load(toml)
    agent = ingest.make_agent(config.model_from(cfg), root, config.settings_from(cfg))
    ctx = KL.open_context(toml, root, model=cfg.model)
    try:
        done = ingest.ingest(ctx, args.pdf, agent, cfg.context, origin=args.origin)
    finally:
        ctx.lake.close()
    print(f"{len(done.facts)} facts, {len(done.rows)} rows written")
    for problem in done.checked.errors + done.checked.warnings:
        print(f"{problem.level} {problem.rule} {problem.path}: {problem.message}")
    return 1 if done.checked.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
