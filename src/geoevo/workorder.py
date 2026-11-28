"""Public goal contracts shared by the work-order intake and task adapters."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from importlib import import_module
import json

WORKORDER_SCHEMA = "geoevo-public-workorder-v1"
WORKORDER_WORKERS = frozenset({
    "geoevo.alignment_task", "geoevo.retainer_task", "geoevo.retainer_directional",
    "geoevo.eccentric_directional", "geoevo.v3_batch10_target", "geoevo.v3_batch10_d1",
})
_SEMANTIC_FIELDS = (
    "task", "goal", "objects", "reference", "targets", "limits", "stability", "successor", "clearance",
)


def make_workorder(
    task, goal, *, objects, reference, targets, limits, stability, successor, clearance,
    instruction, source="legacy_goal",
) -> dict:
    """Declare a task-supported order in its published units and object roles."""
    return {
        "schema": WORKORDER_SCHEMA, "task": task, "goal": goal, "objects": dict(objects),
        "reference": dict(reference), "targets": list(targets), "limits": list(limits),
        "stability": dict(stability), "successor": dict(successor), "clearance": list(clearance),
        "instruction": instruction, "field_sources": dict.fromkeys(_SEMANTIC_FIELDS, source),
    }


def validate_workorder(workorder, expected) -> dict:
    """Bind an explicit order to the exact semantics supported by one worker goal."""
    if not isinstance(workorder, dict) or workorder.keys() != expected.keys():
        raise ValueError("A public work order must supply exactly the documented fields")
    if workorder["schema"] != WORKORDER_SCHEMA:
        raise ValueError("Unsupported public work order schema")
    instruction = workorder["instruction"]
    sources = workorder["field_sources"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("A public work order requires the original instruction")
    if (not isinstance(sources, dict) or sources.keys() != expected["field_sources"].keys()
            or any(not isinstance(source, str) or not source.strip() for source in sources.values())):
        raise ValueError("A public work order requires a source for every semantic field")
    for field in _SEMANTIC_FIELDS:
        try:
            supplied = json.dumps(workorder[field], sort_keys=True, allow_nan=False)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid public work order field: {field}") from exc
        if supplied != json.dumps(expected[field], sort_keys=True, allow_nan=False):
            raise ValueError(f"Public work order conflicts with the task's {field} binding")
    return deepcopy(workorder)


def bind_workorder(task: str, goal: str, workorder: dict | None = None) -> dict:
    """Map a legacy goal or bind a structured order to an allowed task adapter."""
    if task not in WORKORDER_WORKERS:
        raise ValueError(f"No public work order adapter for {task}")
    expected = import_module(task).public_workorder(goal)
    return expected if workorder is None else validate_workorder(workorder, expected)


class PublicWorkOrderAdapter:
    """Publish the order through the adapter's ordinary task context and observations."""

    def __init__(self, *, public_workorder=None, **kwargs):
        self.public_workorder = public_workorder
        super().__init__(**kwargs)

    def get_task_context(self):
        context = super().get_task_context()
        if self.public_workorder is None:
            return context
        return replace(context, metadata={
            **context.metadata, "public_workorder": deepcopy(self.public_workorder),
        })
