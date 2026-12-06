"""Review automatic fine-tuning links and retract the inspected unsupported Octo link."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from kdb_tools import media
from kdb_tools.actions.base import load_row_edits
from kdb_tools.actions.objects import DeleteObjects, read_row

TRAINED_ON = "https://kdb.aegean.ai/vla/classes/trained-on"
FINE_TUNING = "https://kdb.aegean.ai/datasets/roles/fine-tuning"
PRETRAINING = "https://kdb.aegean.ai/datasets/roles/pretraining"
REASON = ("Reviewed Octo evidence supports pretraining on Open X-Embodiment and general fine-tuning "
          "capabilities. It does not establish fine-tuning on the named dataset. Retract this unsupported relationship.")
INSPECTED_QUOTES = (
    "Octo is trained on the Open X-Embodiment dataset [67], a recent effort that pooled many of these aforementioned robot datasets. The Open-X dataset contains approximately 1.5M robot episodes, of which we curate 800k for Octo training.",
    "In this section, we describe the Octo model, our open-source generalist robot policy that can be adapted to new robots and tasks — including new sensory inputs and action spaces — via finetuning.",
    "The block-wise attention structure of the transformer allows us to add or remove inputs and outputs during finetuning: for example, we can add new observations (blue, dashed) or action spaces (purple, dashed) without modifying any pretrained parameters.",
)
PRETRAINING_QUOTE = "Octo is a transformer-based policy pretrained on 800k diverse robot episodes from the Open X-Embodiment dataset [67]."


def normalized_quote(value: str) -> str:
    return " ".join(re.sub(r"[\u2010-\u2015]", "-", value).split())


def evidence_list(row: dict) -> list[dict]:
    value = row.get("evidence") or []
    return json.loads(value) if isinstance(value, str) else value


def manual_review_reason(record) -> str | None:
    """Automatic persistence defers fine-tuning; reviewed ingestion remains available."""
    if record.role and record.role.term_iri and record.role.term_iri.rsplit("/", 1)[-1] == "fine-tuning":
        return ("Fine-tuning requires explicit review of the named model, dataset and training stage; "
                "general adaptation capabilities do not establish this relationship. Use the reviewed-record workflow.")
    return None


def octo_link_iri(ctx) -> str:
    key = (ctx.iri_base + "models/octo", ctx.iri_base + "datasets/open-x-embodiment-dataset", FINE_TUNING)
    checksum = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
    return ctx.iri_base + "trained_on/octo-" + checksum


def retracted_training_row(ctx, iri: str) -> dict | None:
    """Return a clearly marked audit record from a logged deletion, never a QA search row."""
    if not iri.startswith(ctx.iri_base):
        return None
    logs = ctx.lake.con.execute(
        'SELECT action_id, params, row_edits FROM kdb.action_log '
        'WHERE action_type = ? AND reverted_by IS NULL ORDER BY "at" DESC', ["DeleteObjects"]
    ).fetchall()
    for action_id, params, edits in logs:
        params = json.loads(params) if isinstance(params, str) else params
        for edit in load_row_edits(edits):
            if edit["table"] == "trained_on" and edit["iri"] == iri and edit["op"] == "delete":
                return {"iri": iri, **edit["before"], "evidence": evidence_list(edit["before"]), "table": "trained_on",
                        "_retraction": {"action_id": action_id, "reason": params["reason"]}}
    return None


def repair_octo(ctx, *, commit: bool = False) -> dict:
    """Guard the exact inspected evidence before a logged, reversible one-row retraction."""
    iri = octo_link_iri(ctx)
    row = read_row(ctx, "trained_on", iri)
    if row is None:
        return {"status": "already_absent", "iri": iri, "snapshot": ctx.lake.snapshot()}
    model = ctx.iri_base + "models/octo"
    dataset = ctx.iri_base + "datasets/open-x-embodiment-dataset"
    if (row["model"], row["dataset"], row["role"]) != (model, dataset, FINE_TUNING):
        raise ValueError("The target relationship differs from the inspected model, dataset or role. Review it again.")
    expected = {normalized_quote(quote) for quote in INSPECTED_QUOTES}
    refs = evidence_list(row)
    if len(refs) != 3 or {normalized_quote(ref.get("quote", "")) for ref in refs} != expected or any(ref["page"] != 3 for ref in refs):
        raise ValueError("The relationship's evidence has changed. Review it before retracting it.")
    source = ctx.root / "papers" / "2405.12213.pdf"
    sha = media.sha256_of(source.read_bytes())
    if any(ref["sha256"] != sha for ref in refs):
        raise ValueError("The inspected evidence does not match the current Octo PDF bytes.")
    positive = ctx.lake.con.execute(
        "SELECT iri FROM trained_on WHERE model = ? AND dataset = ? AND role = ?",
        [model, dataset, PRETRAINING],
    ).fetchall()
    if len(positive) != 1:
        raise ValueError("Expected one supported Octo/OpenX pretraining row before retracting the incorrect role.")
    positive_row = read_row(ctx, "trained_on", positive[0][0])
    if not any(ref["sha256"] == sha and ref["page"] == 1 and normalized_quote(ref.get("quote", "")) == normalized_quote(PRETRAINING_QUOTE)
               for ref in evidence_list(positive_row)):
        raise ValueError("The retained pretraining row lacks the inspected 800k-episode passage.")
    for analysis_iri, references in ctx.lake.con.execute("SELECT iri, drew_on FROM analyses").fetchall():
        references = json.loads(references) if isinstance(references, str) else references
        if iri in (references or []):
            raise ValueError(f"Saved analysis {analysis_iri} uses this relationship. Review that answer before retracting its source.")

    action = DeleteObjects()
    params = {"class_iri": TRAINED_ON, "iris": [iri], "reason": REASON}
    plan = action.dry_run(ctx, params)
    if len(plan.row_edits) != 1 or plan.row_edits[0].op != "delete" or plan.row_edits[0].iri != iri:
        raise ValueError("The action must retract exactly the inspected relationship.")
    result = {"status": "planned", "iri": iri, "reason": REASON, "snapshot_before": plan.snapshot,
              "action_id": plan.action_id, "before": row, "retained_pretraining": positive[0][0]}
    if not commit:
        return result
    folder = ctx.root.parent / "reports" / "curation"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    receipt = folder / f"octo-training-{stamp}.json"
    with receipt.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, ensure_ascii=False, default=str)
        output.write("\n")
    action.submit(ctx, params, plan)
    if read_row(ctx, "trained_on", iri) is not None or read_row(ctx, "trained_on", positive[0][0]) != positive_row:
        raise ValueError("The post-action row check failed. Inspect the curation receipt and action log.")
    result.update(status="retracted", snapshot_after=ctx.lake.snapshot(), receipt=str(receipt))
    with NamedTemporaryFile(mode="w", dir=folder, encoding="utf-8", delete=False) as output:
        staged_name = output.name
        json.dump(result, output, indent=2, ensure_ascii=False, default=str)
        output.write("\n")
    staged = Path(staged_name)
    try:
        staged.replace(receipt)
    finally:
        staged.unlink(missing_ok=True)
    return result
