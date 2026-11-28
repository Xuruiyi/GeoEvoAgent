"""Independent acceptance gates, frozen artifacts, and complete-request evaluation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess

from cap_harness.artifacts import atomic_json
from geoevo.capabilities import CompiledArtifact, load
from geoevo.experiments import ExperimentRequest, run

_RUNTIME_PACKAGES = (
    "cap-harness",
    "robosuite",
    "mujoco",
    "numpy",
    "scipy",
    "numba",
    "PyOpenGL",
    "opencv-python-headless",
    "ImageIO",
    "imageio-ffmpeg",
)
_RUNTIME_FILES = ("robosuite_bridge.py", "experiments.py", "capabilities.py", "slider_program.py")
_PACKAGE = Path(__file__).resolve().parent
_REPO = _PACKAGE.parents[1]


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _revision(path: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()


def _runtime() -> dict:
    return {
        "python": platform.python_version(),
        "aspire_revision": _revision(_REPO),
        "robosuite_revision": _revision(_REPO / "third_party/robosuite"),
        "packages": {name: metadata.version(name) for name in _RUNTIME_PACKAGES},
    }


def trustworthy(receipt: dict) -> bool:
    return (
        receipt.get("status") == "completed"
        and receipt.get("environment_closed") is True
        and not receipt.get("finalization_errors")
        and bool(receipt.get("run_id"))
    )


def _gate(parents: list[dict], children: list[dict], partition: str) -> dict:
    prior = [row for row in parents if row["partition"] == partition]
    new = [row for row in children if row["partition"] == partition]
    cells = lambda rows: [
        (row["condition"], row["goal"], row["seed"], row["repeat"]) for row in rows
    ]
    if not prior or cells(prior) != cells(new):
        raise ValueError(f"Unmatched independent {partition} denominator")
    parent_successes = sum(row.get("task_success") is True for row in prior)
    child_successes = sum(row.get("task_success") is True for row in new)
    parent_clean = all(trustworthy(row) and not row.get("constraints") for row in prior)
    child_clean = all(trustworthy(row) and not row.get("constraints") for row in new)
    return {
        "partition": partition,
        "requests_per_version": len(prior),
        "parent_successes": parent_successes,
        "candidate_successes": child_successes,
        "parent_valid": parent_clean and parent_successes == len(prior),
        "candidate_preserved": child_clean and child_successes >= parent_successes,
        "parent_steps": sum(row.get("steps_executed") or 0 for row in prior),
        "candidate_steps": sum(row.get("steps_executed") or 0 for row in new),
    }


def validate(
    parent: CompiledArtifact, candidate: CompiledArtifact, receipts: Iterable[dict]
) -> dict:
    """Accept a measured improvement only after independent selection and regression."""
    if candidate.parent != parent.version:
        raise ValueError("Candidate must identify the exact parent program")
    rows = list(receipts)
    prior = [row for row in rows if row["version"] == parent.version]
    child = [row for row in rows if row["version"] == candidate.version]
    choice = _gate(prior, child, "selection")
    regression = _gate(prior, child, "regression")
    parent_valid = bool(choice["parent_valid"] and regression["parent_valid"])
    candidate_valid = bool(choice["candidate_preserved"] and regression["candidate_preserved"])
    improved = choice["candidate_steps"] < choice["parent_steps"]
    accepted = parent_valid and candidate_valid and improved
    if not parent_valid:
        reason = "parent_failed_independent_validation"
    elif not candidate_valid:
        reason = "candidate_failed_independent_selection_or_regression"
    elif not improved:
        reason = "candidate_did_not_reduce_selection_steps"
    else:
        reason = "candidate_preserved_success_and_reduced_selection_steps"
    return {
        "accepted": accepted,
        "parent_valid": parent_valid,
        "parent": parent.version,
        "candidate": candidate.version,
        "active_version": candidate.version
        if accepted
        else parent.version
        if parent_valid
        else None,
        "reason": reason,
        "selection": choice,
        "regression": regression,
    }


@dataclass(frozen=True, slots=True)
class FrozenProgram:
    artifact: CompiledArtifact
    config: dict
    decision: dict
    evidence: list[dict]
    runtime: dict


def freeze(
    artifact: CompiledArtifact,
    *,
    directory: Path,
    config: dict,
    decision: dict,
    evidence: list[dict],
) -> None:
    """Archive exact compiled and dependency source alongside its original run references."""
    if decision["active_version"] != artifact.version:
        raise ValueError("Only the independently chosen version can be frozen")
    directory.mkdir(parents=True)
    (directory / "program.py").write_text(artifact.source, encoding="utf-8")
    atomic_json(directory / "program.json", artifact.manifest())
    atomic_json(directory / "config.json", config)
    atomic_json(directory / "decision.json", decision)
    atomic_json(directory / "evidence.json", evidence)
    atomic_json(directory / "runtime.json", _runtime())
    runtime_source = directory / "runtime-source"
    runtime_source.mkdir()
    for filename in _RUNTIME_FILES:
        (runtime_source / filename).write_bytes((_PACKAGE / filename).read_bytes())


def recover(directory: Path) -> FrozenProgram:
    """Reopen the exact version, runtime dependencies and linked ASPIRE evidence after restart."""
    artifact = load(directory)
    config = _read(directory / "config.json")
    decision = _read(directory / "decision.json")
    evidence = _read(directory / "evidence.json")
    runtime = _read(directory / "runtime.json")
    if decision["active_version"] != artifact.version or config["max_steps"] != artifact.max_steps:
        raise ValueError(
            "The frozen version, acceptance record and execution configuration disagree"
        )
    if runtime != _runtime():
        raise ValueError(
            "The installed ASPIRE/Robosuite runtime differs from the frozen dependency identities"
        )
    for filename in _RUNTIME_FILES:
        snapshot = directory / "runtime-source" / filename
        if (_PACKAGE / filename).read_bytes() != snapshot.read_bytes():
            raise ValueError(f"Runtime source differs from its frozen version: {filename}")
    for entry in evidence:
        receipt = _read(directory.parent / entry["receipt"])
        if receipt["run_id"] != entry["run_id"]:
            raise ValueError(f"Mismatched run evidence for {entry['receipt']}")
        if entry["run_dir"] is not None:
            run_dir = directory.parent / entry["run_dir"]
            if _read(run_dir / "pair.json")["run_id"] != entry["run_id"]:
                raise ValueError(f"Mismatched pair evidence for {entry['receipt']}")
            _read(run_dir / "outcome.json")
    return FrozenProgram(artifact, config, decision, evidence, runtime)


def evaluate(frozen: FrozenProgram, request: ExperimentRequest, output_dir: Path) -> dict:
    """Run a frozen complete request and preserve independently scored evidence."""
    if request.version != frozen.artifact.version or request.partition != "final-test":
        raise ValueError(
            "A final request must name the frozen version and use the final-test partition"
        )
    if request.max_steps != frozen.artifact.max_steps:
        raise ValueError("The final request must keep the frozen step budget")
    return run(request, frozen.artifact.source, output_dir)
