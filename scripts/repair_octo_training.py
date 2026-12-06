"""Plan or apply the reviewed correction to Octo's unsupported OpenX fine-tuning link."""

import argparse

from kdb_tools.actions import Failed
from kdbagent import lake
from kdbagent.training_curation import repair_octo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", action="store_true")
    args = parser.parse_args()
    ctx = None
    try:
        toml = lake.find_config().resolve()
        ctx = lake.open_context(toml, toml.parent / "kdb")
        result = repair_octo(ctx, commit=args.commit)
        print("Model requests: 0")
        print("Row identifier:", result["iri"])
        if result["status"] == "already_absent":
            print("ALREADY ABSENT: no database writes.")
        else:
            print("Reason:", result["reason"])
            print("Retained pretraining row:", result["retained_pretraining"])
            if result["status"] == "planned":
                print("DRY RUN OK: retract exactly 1 unsupported training relationship.")
                print("No database writes. Add --commit to archive the row and submit DeleteObjects.")
            else:
                print("Backup receipt:", result["receipt"])
                print("Logged DeleteObjects action:", result["action_id"])
                print("RETRACTED: 1 unsupported relationship; the supported pretraining row is unchanged.")
        return 0
    except (OSError, ValueError, Failed) as problem:
        print("STOP:", problem)
        return 1
    finally:
        if ctx is not None:
            ctx.lake.close()


if __name__ == "__main__":
    raise SystemExit(main())
