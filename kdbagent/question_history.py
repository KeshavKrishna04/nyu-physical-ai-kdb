"""Keep the questions and their cited answers in SQLite next to the kDB."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from .citation_viewer import row_url


def append(root: Path, record: dict) -> None:
    path = root.parent / "history.sqlite3"
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("""
            CREATE TABLE IF NOT EXISTS questions (
                id INTEGER PRIMARY KEY,
                asked_at TEXT NOT NULL,
                record TEXT NOT NULL
            )
        """)
        database.execute("INSERT INTO questions(asked_at, record) VALUES (?, ?)",
                         (record["asked_at"], json.dumps(record, ensure_ascii=False)))


def show(root: Path, *, paper: str | None = None) -> None:
    path = root.parent / "history.sqlite3"
    if not path.is_file():
        print("No questions yet.")
        return
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as database:
        records = database.execute("SELECT asked_at, record FROM questions ORDER BY id DESC").fetchall()
    if not records:
        print("No questions yet.")
        return
    for asked_at, raw in records:
        entry = json.loads(raw)
        if paper and not any(
            ref["paper"].removesuffix(".pdf") == paper.removesuffix(".pdf")
            for claim in entry["claims"] for ref in claim["citations"]
        ):
            continue
        commit = entry["kdb_commit"] or "unavailable"
        print(f"\n{asked_at} | lake snapshot {entry['lake_snapshot']} | kDB commit {commit}")
        print("Question:", entry["question"])
        if not entry["answerable"]:
            print("Insufficient stored evidence:", entry["note"])
        for claim in entry["claims"]:
            print(claim["text"])
            for ref in claim["citations"]:
                print(f"  {ref['paper']}, PDF page {ref['page']} | evidence {ref['evidence_index']}")
                print("  Open database evidence:", row_url(ref["row_iri"], ref["evidence_index"]))
        if entry.get("analysis_iri"):
            print("Analysis:", "analyses/" + entry["analysis_iri"].rsplit("/", 1)[-1])
            print("Open saved analysis:", row_url(entry["analysis_iri"]))
