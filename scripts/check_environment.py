"""Check local setup without contacting a model or printing credentials."""
from __future__ import annotations
import argparse
import importlib
import importlib.metadata
import os
import platform
import sys
import tomllib
from pathlib import Path

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("kdb.toml"))
    args = parser.parse_args()
    errors = []
    print("Python:", platform.python_version())
    print("Interpreter:", sys.executable)
    print("Operating system:", platform.system())
    if sys.version_info < (3, 11):
        errors.append("Python >=3.11 is required; this guide uses Python 3.12.")
    for module, distribution in [
        ("pydantic_ai", "pydantic-ai-slim"), ("pydantic", "pydantic"),
        ("pdfplumber", "pdfplumber"), ("pypdf", "pypdf"),
        ("duckdb", "duckdb"), ("kdb_tools", "kdb-tools"), ("physical_ai_kdb", "physical-ai-kdb")
    ]:
        try:
            importlib.import_module(module)
            print(f"{distribution}: {importlib.metadata.version(distribution)}")
        except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
            errors.append(f"{distribution}: {exc}")
    if not args.config.exists():
        errors.append("kdb.toml is missing. Copy the starter's example and select your endpoint.")
    else:
        config = tomllib.loads(args.config.read_text(encoding="utf-8"))
        if "api_key" in config:
            errors.append("Remove the literal api_key field; use api_key_env.")
        print("Model:", config.get("model", "(not set)"))
        print("Context cap:", config.get("context", 32768))
        env_name = config.get("api_key_env")
        if env_name:
            present = bool(os.environ.get(env_name))
            print(f"{env_name}: " + ("SET (value hidden)" if present else "NOT SET"))
            if not present:
                errors.append(f"Set {env_name} in this terminal before a model call.")
        print("Lake configured:", "lake" in config)
    for message in errors:
        print("FIX:", message)
    print("LOCAL CHECK " + ("FAILED" if errors else "PASSED"))
    print("This check does not prove model connectivity, extraction quality, or corpus grounding.")
    return 1 if errors else 0

if __name__ == "__main__":
    raise SystemExit(main())

