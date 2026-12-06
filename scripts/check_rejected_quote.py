"""Replay a saved PDF grounding failure locally, without an API key or a lake connection."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

import pdfplumber
from kdb_tools.locate import find_quote_lines

from kdbagent.paper_ingest import VERSION
from kdbagent.pdf_quotes import source_spelling


def saved_quotes(pdf, sha, page, stage):
    folder = pdf.parents[2] / "reports" / "paper-ingestion" / f"{pdf.stem}-{sha[:12]}-v{VERSION}"
    markers = sorted(folder.glob(f"split-{stage}-*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for marker in markers:
        record = json.loads(marker.read_text(encoding="utf-8"))
        if page not in record.get("pages", []) or record.get("stage") != stage:
            continue
        quotes = []
        for line in record.get("reason", "").splitlines():
            match = re.fullmatch(rf"page {page}: (.+) is not on that page", line)
            if match:
                # The course validator formats each quote with Python's repr.
                try:
                    quote = ast.literal_eval(match[1])
                except (SyntaxError, ValueError):
                    continue  # A truncated error message is insufficient to reconstruct a quote.
                if isinstance(quote, str) and quote.strip() and quote not in quotes:
                    quotes.append(quote)
        if quotes:
            print("Reading saved feedback from", marker.name)
            return quotes
    return []


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--page", required=True, type=int)
    parser.add_argument("--stage", choices=["models", "datasets"], default="models")
    parser.add_argument("--quote", help="Check this complete quote instead of reading a split marker.")
    args = parser.parse_args(argv)
    pdf = args.pdf.resolve()
    if not pdf.is_file():
        parser.exit(2, f"PDF file not found: {pdf}\n")
    with pdf.open("rb") as source:
        sha = hashlib.file_digest(source, "sha256").hexdigest()
    print(f"PDF: {pdf.name} | page {args.page} | SHA-256 {sha}")
    print("Local quote check. Model requests: 0.")
    with pdfplumber.open(pdf) as doc:
        if not 1 <= args.page <= len(doc.pages):
            parser.exit(2, f"Choose a PDF page from 1 to {len(doc.pages)}.\n")
        quotes = [args.quote] if args.quote else saved_quotes(pdf, sha, args.page, args.stage)
        if not quotes:
            parser.exit(2, "No complete rejected quote found in this PDF's cache. Pass --quote with the original text.\n")
        page = doc.pages[args.page - 1]
        failed = 0
        for quote in quotes:
            spelling = source_spelling(page, quote)
            if not spelling:
                print("UNRESOLVED:", quote)
                failed += 1
                continue
            boxes = find_quote_lines(page, spelling)
            if len(boxes) != 1:
                print(f"AMBIGUOUS: {len(boxes)} locations for {spelling}")
                failed += 1
                continue
            print("MATCH:", "PDF line-end spelling restored" if spelling != quote else "original spelling")
            print("Verified quote:", spelling)
            print(f"PDF page {args.page} | {len(boxes[0])} highlight lines | first bbox {boxes[0][0]}")
    if failed:
        return 1
    print("PASS: every checked quote has a unique location on the cited PDF page.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
