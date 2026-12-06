"""Ask about models, datasets, training and results. Use --show for a cited HTML answer."""

from __future__ import annotations

import argparse
import os
import webbrowser
from pathlib import Path

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from kdb_tools import config
from kdbagent import question
from kdbagent.model_settings import allowed_endpoint, safe_text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--config", type=Path, default=Path("kdb.toml"))
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args(argv)
    if not args.run:
        print("No model called. Add --run to ask the configured free/local model.")
        return 0

    key = ""
    try:
        toml = args.config.resolve()
        cfg = config.load(toml)
        key = cfg.api_key
        if not allowed_endpoint(cfg):
            raise ValueError("Use an explicit OpenRouter :free model or localhost endpoint.")
        page = question.run(toml, toml.parent / "kdb", cfg, args.question, record_history=False)
        if args.show:
            webbrowser.open(page.resolve().as_uri())
        return 0
    except Exception as exc:
        print(f"FAIL ({type(exc).__name__}): {safe_text(exc, key)}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
