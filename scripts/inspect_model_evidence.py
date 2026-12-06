"""Read a model's stored quotes for one paper and print their citation identifiers."""

import argparse

from kdb_tools.locate import norm

from kdbagent import lake
from kdbagent.model_writer import model_rows, normalized_name


def matching_text(text):
    # A PDF can spell a word across two lines, e.g. "de- coder".
    return norm(text).casefold().replace("-", "").replace("\u00ad", "")


def inspect(ctx, name, paper, contains):
    source = ctx.lake.con.execute("SELECT media FROM papers WHERE arxiv_id = ?", [paper]).fetchone()
    if source is None:
        print(f"No stored paper row for {paper}.")
        return 1
    query = normalized_name(name)
    keyword = matching_text(contains)
    total = 0
    matches = 0
    for row in model_rows(ctx):
        names = [row["title"], *(row.get("aliases") or [])]
        if not any(query in normalized_name(label) for label in names if label):
            continue
        for index, ref in enumerate(row["evidence"]):
            if ref.get("sha256") != source[0]:
                continue
            total += 1
            quote = ref.get("quote") or ""
            if keyword not in matching_text(quote):
                continue
            matches += 1
            print(f'{row["title"]} | models/{row["iri"]}#evidence/{index}')
            print(f'{paper}.pdf, PDF page {ref["page"]} | bbox {ref.get("bbox")}')
            print(quote)
    print(f"{matches} matching quotes out of {total} stored for this model selection and paper.")
    return 0 if matches else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="all or part of a model name or alias")
    parser.add_argument("--paper", required=True, help="arXiv ID used in the papers table")
    parser.add_argument("--contains", default="", help="optional text to find in stored quotes")
    args = parser.parse_args(argv)
    config = lake.find_config().resolve()
    ctx = lake.open_context(config, config.parent / "kdb")
    try:
        print("Model requests: 0.")
        return inspect(ctx, args.model, args.paper, args.contains)
    finally:
        ctx.lake.close()


if __name__ == "__main__":
    raise SystemExit(main())
