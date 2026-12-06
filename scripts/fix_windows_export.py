"""Apply the Windows export/restore fixes to the project's kdb-tools 0.5.1.

Run from the project root:
    uv run python scripts/fix_windows_export.py --self-test

Version 3 corrects the catalog serialization used by the previous restore fix:
1. Close the database connection before reading its catalog file for export.
2. Store the restored data path with forward slashes throughout. DuckLake's
   StorePath uses this portable representation even on Windows. Native Windows
   paths are suitable for filesystem operations, but not for this metadata row.

--self-test uses a temporary database, exports and restores it, then verifies
its rows, media and catalog path. It never opens the project's database or calls
an AI model. Run the course's pytest suite after this check succeeds.

The existing checkpoint, snapshot checks and file hashing stay intact.
Export while no other commands are writing to the lake.

The patch is backed up, guarded against unexpected source/version changes and
safe to repeat. It changes installed Python code only, never a database or PDF.
Keep this script with your source and rerun after recreating or reinstalling the
environment if the installed upstream version still contains the same bug.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

BEFORE = '''        lake.con.execute("CHECKPOINT __ducklake_metadata_lake")  # fold the write-ahead log into the file we copy
        files["catalog/" + Path(cfg.catalog).name] = Path(cfg.catalog).read_bytes()
    finally:
        lake.close()
    dest.mkdir(parents=True, exist_ok=True)
'''

AFTER = '''        lake.con.execute("CHECKPOINT __ducklake_metadata_lake")  # fold the write-ahead log into the file we copy
    finally:
        lake.close()
    # Close our database handle before reading the catalog: Windows enforces its file lock.
    files["catalog/" + Path(cfg.catalog).name] = Path(cfg.catalog).read_bytes()
    dest.mkdir(parents=True, exist_ok=True)
'''

IMPORT_BEFORE = 'import json\nimport shutil\n'
IMPORT_AFTER = 'import json\nimport os\nimport shutil\n'

RESTORE_BEFORE = '    data_path = str((into / "data").resolve()) + "/"\n'
RESTORE_V2 = '''    # Match DuckLake's native directory separator, including the trailing separator.
    data_path = os.path.join(str((into / "data").resolve()), "")
'''
RESTORE_AFTER = '''    # DuckLake StorePath serializes catalog paths with forward slashes, even on Windows.
    data_path = (into / "data").resolve().as_posix() + "/"
'''


def replace_once(text: str, before: str, after: str, label: str, newline: str) -> str:
    before, after = before.replace("\n", newline), after.replace("\n", newline)
    if text.count(after) == 1 and before not in text:
        return text
    if text.count(before) != 1 or after in text:
        raise ValueError(f"Unexpected {label} source. Nothing was changed.")
    return text.replace(before, after, 1)


def patch_bytes(original: bytes) -> bytes:
    text = original.decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    updated = replace_once(text, BEFORE, AFTER, "export", newline)
    # Remove the os import added by v2; v3 uses pathlib's portable serialization.
    updated = replace_once(updated, IMPORT_AFTER, IMPORT_BEFORE, "imports", newline)
    v2 = RESTORE_V2.replace("\n", newline)
    if updated.count(v2) == 1:
        updated = updated.replace(v2, RESTORE_BEFORE.replace("\n", newline), 1)
    updated = replace_once(updated, RESTORE_BEFORE, RESTORE_AFTER, "restore", newline)
    compile(updated, "kdb_tools/export.py", "exec")
    return updated.encode("utf-8")


def self_test() -> None:
    """Check the installed implementation in an isolated, disposable lake."""
    import importlib
    import platform

    import duckdb

    importlib.invalidate_caches()
    from kdb_tools.export import export, restore
    from kdb_tools.lake import Lake, LakeConfig, load_config, store_for

    print(f"SELF-TEST: {platform.system()}, Python {platform.python_version()}, DuckDB {duckdb.__version__}", flush=True)
    with tempfile.TemporaryDirectory(prefix="kdb-export-selftest-", ignore_cleanup_errors=True) as folder:
        root = Path(folder)
        catalog = root / "original" / "catalog.ducklake"
        catalog.parent.mkdir()
        cfg = LakeConfig(catalog=catalog, data_path=(catalog.parent / "data").as_posix() + "/",
                         team="compatibility-check", iri_base="https://example.invalid/compatibility-check/")
        payload = b"temporary compatibility test media\n"
        digest = hashlib.sha256(payload).hexdigest()
        lake = Lake.open(cfg)
        try:
            version = lake.con.execute("SELECT extension_version FROM duckdb_extensions() WHERE extension_name='ducklake'").fetchone()[0]
            print(f"SELF-TEST: DuckLake {version}", flush=True)
            lake.ensure_system_tables()
            lake.con.execute("CREATE TABLE compatibility_probe(value INTEGER)")
            lake.con.execute("INSERT INTO compatibility_probe VALUES (17), (37)")
            store = store_for(cfg)
            media_key = store.put(digest, payload)
            lake.con.execute("INSERT INTO kdb.media(sha256, object_key) VALUES (?, ?)", [digest, media_key])
        finally:
            lake.close()
        snapshot = export(cfg, root / "unused-bundle", root / "export")
        restored_cfg = restore(snapshot, root / "restored")
        con = duckdb.connect(str(restored_cfg.catalog), read_only=True)
        try:
            stored = con.execute("SELECT value FROM ducklake_metadata WHERE key='data_path'").fetchone()[0]
        finally:
            con.close()
        expected = (root / "restored" / "data").resolve().as_posix() + "/"
        if stored != expected:
            raise RuntimeError(f"Restored catalog path is {stored!r}; expected {expected!r}.")
        print("PASS: restored catalog path uses DuckLake's portable format.", flush=True)
        restored = Lake.open(restored_cfg)
        try:
            rows = restored.con.execute("SELECT value FROM compatibility_probe ORDER BY value").fetchall()
            if rows != [(17,), (37,)]:
                raise RuntimeError(f"Restored rows differ: {rows!r}")
            if store_for(restored_cfg).get(media_key) != payload:
                raise RuntimeError("Restored media bytes differ.")
        finally:
            restored.close()
        reopened_cfg = load_config(root / "restored" / "kdb.toml")
        if reopened_cfg is None:
            raise RuntimeError("The restored kdb.toml has no lake configuration.")
        reopened = Lake.open(reopened_cfg)
        try:
            if reopened.con.execute("SELECT sum(value) FROM compatibility_probe").fetchone()[0] != 54:
                raise RuntimeError("Reopening through kdb.toml changed the rows.")
        finally:
            reopened.close()
        print("PASS: export, restore, rows, media and reopening through kdb.toml.", flush=True)
    print("SELF-TEST PASSED. No project database or PDF was opened; no model was called.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="show the proposed change without writing")
    group.add_argument("--self-test", action="store_true", help="after applying, check export and restore in a temporary lake")
    args = parser.parse_args()
    root = Path.cwd().resolve()
    if not (root / "pyproject.toml").is_file():
        raise ValueError("Run this from the project folder containing pyproject.toml.")
    project_env = (root / ".venv").resolve()
    if Path(sys.prefix).resolve() != project_env:
        raise ValueError("Use uv run python scripts/fix_windows_export.py in this project's .venv.")
    version = importlib.metadata.version("kdb-tools")
    if version != "0.5.1":
        raise ValueError(f"Installed kdb-tools is {version}; this patch is only for 0.5.1. Nothing was changed.")
    spec = importlib.util.find_spec("kdb_tools.export")
    if spec is None or spec.origin is None:
        raise ValueError("Cannot locate kdb_tools.export.")
    target = Path(spec.origin).resolve()
    if not target.is_relative_to(project_env):
        raise ValueError("The installed exporter is outside the project environment. Nothing was changed.")
    original = target.read_bytes()
    updated = patch_bytes(original)
    if updated == original:
        print("ALREADY APPLIED: Windows export/restore compatibility fixes (v3).")
        if args.self_test:
            self_test()
        return 0
    diff = "".join(difflib.unified_diff(
        original.decode("utf-8").splitlines(keepends=True),
        updated.decode("utf-8").splitlines(keepends=True),
        fromfile="kdb_tools/export.py (original)", tofile="kdb_tools/export.py (patched)"))
    if args.check:
        print(diff)
        print("CHECK ONLY: no files changed.")
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup = root / "reports" / "compatibility-backups" / f"kdb-tools-export-{stamp}"
    backup.mkdir(parents=True, exist_ok=False)
    (backup / "export.py.original").write_bytes(original)
    (backup / "change.diff").write_text(diff, encoding="utf-8")
    record = {"package": "kdb-tools", "version": version, "target": str(target),
              "before_sha256": hashlib.sha256(original).hexdigest(),
              "after_sha256": hashlib.sha256(updated).hexdigest(),
              "patch_version": 3,
              "changes": ["Copy the catalog after checkpointing and closing the export connection.",
                          "Serialize restored catalog paths with forward slashes, matching DuckLake StorePath."]}
    (backup / "patch.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    fd, name = tempfile.mkstemp(prefix="export-fix-", suffix=".tmp", dir=target.parent)
    pending = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(updated)
        if target.read_bytes() != original:
            raise RuntimeError("Exporter changed during patching; stopped without replacing it.")
        os.replace(pending, target)  # breaks any package-cache hard link; never edits that cache
    finally:
        pending.unlink(missing_ok=True)
    print("APPLIED: Windows export/restore compatibility fixes (v3).")
    print(f"Updated: {target}")
    print(f"Backup and diff: {backup}")
    print("No database, PDF, test or project configuration was modified.")
    if args.self_test:
        self_test()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"PATCH STOPPED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
