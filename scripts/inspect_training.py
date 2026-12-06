"""Print training roles and their actual evidence from the local lake."""

import argparse
from pathlib import Path

from kdbagent import lake
from kdbagent.model_qa import QAContext, read_rows, search_named
from kdbagent.record_extraction import term_catalog
from kdb_tools.tools import KdbTools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    args = parser.parse_args()
    toml = lake.find_config().resolve()
    ctx = lake.open_context(toml, toml.parent / "kdb")
    try:
        deps = QAContext(KdbTools(ctx.root, ctx=ctx))
        rows = read_rows(deps, """
            SELECT t.iri, t.model, t.dataset, t.role, t.evidence,
                   m.title, m.aliases, d.title AS dataset_title
            FROM trained_on t JOIN models m ON t.model=m.iri JOIN datasets d ON t.dataset=d.iri
            ORDER BY t.iri
        """)
        terms = term_catalog(ctx.root)
        selected = search_named(deps, args.model, "trained_on", rows)
        for row in selected:
            print("\nRow identifier:", row["iri"])
            print("Model:", row["title"], "| Dataset:", row["dataset_title"])
            print("Role:", terms.get(row["role"], {}).get("label", row["role"]))
            print("Role IRI:", row["role"])
            for index, ref in enumerate(row["evidence"]):
                print(f"  evidence {index}, PDF page {ref['page']}: {ref.get('quote', ref.get('value', ''))}")
        print(f"\n{len(selected)} training relationships inspected. Model requests: 0.")
    finally:
        ctx.lake.close()


if __name__ == "__main__":
    main()
