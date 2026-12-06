"""Reuse the LIBERO benchmark's task and suite mappings across reviewed result imports."""

from __future__ import annotations

import io

import pdfplumber
from kdb_tools.locate import find_quote

from .model_writer import normalized_name
from .table_results import ROBOTICS, one_box

BENCHMARK_PDF = "2306.03310.pdf"
TASK_QUOTES = {
    "Spatial": "request the robot to place a bowl",
    "Object": "request the robot to pick-place a unique object",
    "Goal": "share the same objects with fixed spatial relationships but differ only in the task goal",
}
GOAL_TASK_TERMS = ("Tabletop manipulation", "Robotic manipulation", "Robot manipulation",
                   "Object manipulation", "Language-conditioned manipulation", "Manipulation")


def ontology_term(catalog: dict, kind: str, name: str) -> str | None:
    wanted = normalized_name(name)
    canonical = ROBOTICS + f"{kind}/{wanted.replace(' ', '-')}"
    matches = [iri for iri, term in catalog.items() if term["kind"] == kind and "robotics" in term["families"]
               and (iri == canonical or any(normalized_name(label) == wanted
                    for label in [term["label"], *(term["aliases"] or [])]))]
    if len(matches) > 1:
        raise ValueError(f"The ontology maps {name!r} to multiple {kind} terms.")
    return matches[0] if matches else None


def evidence(sha256: str, page, quote: str, bbox: list[float]) -> dict:
    return {"sha256": sha256, "page": page.page_number, "quote": quote, "bbox": bbox}


def suite_context(benchmark_bytes: bytes, sha256: str, labels: list[str]) -> dict[str, dict]:
    """Locate the task-scope evidence in the benchmark's Task Suites section."""
    anchor = TASK_QUOTES["Object"]
    with pdfplumber.open(io.BytesIO(benchmark_bytes)) as document:
        for page in document.pages:
            if find_quote(page, anchor):
                return {label: evidence(sha256, page, TASK_QUOTES[label], one_box(page, TASK_QUOTES[label]))
                        for label in labels}
    raise ValueError(f"Could not locate the Task Suites section in the registered {BENCHMARK_PDF}.")


def suite_terms(catalog: dict, label: str) -> tuple[str | None, str | None]:
    """Return only existing robotics Terms matching the documented suite and task."""
    suite = ontology_term(catalog, "benchmarks", f"LIBERO-{label}")
    if label == "Goal":
        task_names = GOAL_TASK_TERMS
    elif label == "Long":
        task_names = ("Long-horizon manipulation",)
    else:
        task_names = ("Pick and place",)
    task = next((iri for name in task_names if (iri := ontology_term(catalog, "tasks", name))), None)
    return task, suite
