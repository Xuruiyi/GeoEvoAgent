"""Bind the three actor allocations to distinct journals and one batch ceiling."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
from pathlib import Path

from geoevo.m3_actor import read_json
from geoevo.open_actor_provider import BOUNDED, CHANNELS, FIXTURE, VALIDATION_LIMITS

ALLOCATIONS = {
    "probes": {"calls": 2, "input": 100_000, "output": 20_000},
    "learning": {"calls": 36, "input": 1_800_000, "output": 360_000},
    "fixed-u": {"calls": 6, "input": 300_000, "output": 60_000},
}
LIMITS = {key: sum(part[key] for part in ALLOCATIONS.values()) for key in CHANNELS}
FIRST_PROGRAM = "d1"
FORMAL_D0 = "formal-d0"
ROUTE_VALIDATION = "route-validation"
D0_LIMITS = {"calls": 96, "input": 4_800_000, "output": 960_000}
INDEPENDENT_LIMITS = {FIRST_PROGRAM: ALLOCATIONS["learning"],
                      FORMAL_D0: D0_LIMITS, ROUTE_VALIDATION: VALIDATION_LIMITS}
LIMIT_FIELDS = {"calls": "max_calls", "input": "max_model_input", "output": "max_model_output"}
PROJECT_FIELDS = {"calls": "experiment_actor_entries", "input": "input", "output": "output"}


@contextmanager
def lock(path: Path):
    with path.with_name(f".{path.name}.dispatch.lock").open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def limits(config: dict) -> dict:
    return {key: config[field] for key, field in LIMIT_FIELDS.items()}


def load(path: Path) -> tuple[dict, dict[str, Path]]:
    ledger = read_json(path)
    scope = ledger.get("scope")
    if scope in INDEPENDENT_LIMITS:
        limit = ledger.get("limits", {})
        ceiling = INDEPENDENT_LIMITS[scope]
        if (ledger.get("schema") != 1 or set(limit) != set(CHANNELS)
                or any(type(value) is not int or not 0 < value <= ceiling[key]
                       for key, value in limit.items())
                or ledger.get("allocations") != {scope: limit}):
            raise ValueError(f"{scope} actor ledger needs an independent bounded allocation")
    elif (ledger.get("schema") != 1 or ledger.get("limits") != LIMITS
          or ledger.get("allocations") != ALLOCATIONS):
        raise ValueError("Actor ledger differs from the frozen pilot allocations")
    limit = ledger["limits"]
    remaining = ledger.get("project_remaining_at_start", {})
    if any(type(remaining.get(key)) is not int or remaining[key] < limit[key] for key in CHANNELS):
        raise ValueError("Actor pilot cap exceeds the inherited project balance")
    parent = read_json(path.parent / ledger["parent_budget"])
    parent_remaining = parent.get("closed_balance", parent.get(
        "project_remaining_uncommitted", parent.get("project_remaining", {})
    ))
    if parent.get("status") != "closed" or remaining != {
        key: parent_remaining.get(field) for key, field in PROJECT_FIELDS.items()
    }:
        raise ValueError("Actor ledger does not inherit the closed project balance")
    if set(ledger["journals"]) != set(ledger["allocations"]):
        raise ValueError("Register exactly one journal per actor allocation")
    journals = {key: (path.parent / value).resolve() for key, value in ledger["journals"].items()}
    if len(set(journals.values())) != len(journals) or any(
        not directory.is_relative_to(path.parent.resolve())
        or (directory == path.parent.resolve() and scope not in (FIRST_PROGRAM, ROUTE_VALIDATION))
        for directory in journals.values()
    ):
        raise ValueError("Actor journals must be distinct directories inside the batch")
    return ledger, journals


def bind(root: Path, config: dict) -> Path:
    path = Path(config["batch_ledger"]).resolve()
    registration, journals = load(path)
    fixture = registration.get("test_only") is True
    if fixture and config["backend"] != FIXTURE:
        raise ValueError("A test-only actor journal requires the explicit provider fixture")
    if not fixture and config["backend"] != BOUNDED:
        raise ValueError("A live actor journal cannot use a fixture or an unenforceable route")
    allocation = config.get("batch_allocation")
    if journals.get(allocation) != root.resolve() or limits(config) != registration["allocations"][allocation]:
        raise ValueError("Actor journal or limits do not match their registered batch allocation")
    return path


def bound_batch(root: Path, config: dict) -> Path | None:
    if config["backend"] == BOUNDED or (
        config["backend"] == FIXTURE and "batch_ledger" in config
    ):
        return bind(root, config)
    return None


def assert_batch_open(path: Path) -> None:
    batch = path.parent / "budget.json"
    if not batch.is_file() or read_json(batch).get("status") != "active":
        raise ValueError("The batch budget must be active before new actor submissions")
