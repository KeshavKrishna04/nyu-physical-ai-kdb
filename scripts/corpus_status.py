"""Count assigned PDFs and lake Paper rows using the project's existing manifest."""

import json

from kdbagent import lake


def main() -> None:
    config = lake.find_config().resolve()
    project = config.parent
    papers = json.loads((project / "paper_manifest.json").read_text(encoding="utf-8-sig"))["papers"]
    initial = {p["arxiv_id"] for p in papers if not p["ingest_last"]}
    held_out = {p["arxiv_id"] for p in papers if p["ingest_last"]}
    bundle = project / "kdb"
    local = {p.stem for p in (bundle / "papers").glob("*.pdf") if p.is_file()}
    ctx = lake.open_context(config, bundle)
    try:
        media = dict(ctx.lake.con.execute("SELECT arxiv_id, media FROM papers").fetchall())
        stored = set(media)
        completed = set()
        for path in (project / "reports" / "paper-ingestion").glob("*/receipt-*.json"):
            receipt = json.loads(path.read_text(encoding="utf-8-sig"))
            paper = receipt.get("paper")
            if (paper in initial and paper in media and receipt.get("pdf_sha256") == media[paper]
                    and receipt.get("checks", {}).get("errors") == []
                    and {"models", "datasets", "trained_on"}.issubset(receipt.get("stages", []))):
                completed.add(paper)
        print(f"Lake snapshot {ctx.lake.snapshot()}")
        print(f"Initial PDFs present: {len(initial & local)}/{len(initial)}")
        print(f"Initial papers with a lake Paper row: {len(initial & stored)}/{len(initial)}")
        print(f"Initial papers with a matching successful --records receipt: {len(completed)}/{len(initial)}")
        print("Missing initial Paper rows:", ", ".join(sorted(initial - stored)) or "none")
        print("Held-out Paper rows:", ", ".join(sorted(held_out & stored)) or "none")
        print("A Paper row confirms registration. Evidence and result coverage require review.")
        available = sorted((initial & local) - stored)
        if available:
            print("Next available initial paper without a Paper row:")
            print(f"uv run kdb ingest kdb/papers/{available[0]}.pdf --records --pages-per-chunk 2 "
                  "--max-requests 12 --defer-rejected-dataset-pages")
    finally:
        ctx.lake.close()


if __name__ == "__main__":
    main()
