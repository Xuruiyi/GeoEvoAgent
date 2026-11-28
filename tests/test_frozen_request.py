"""Exercise registered retainer requests in fresh consumers with local receipts."""

from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

from cap_harness.artifacts import atomic_json
from geoevo import frozen_capability as consumer
from geoevo import frozen_request, open_budget
from geoevo.m3_supplement import read

PARENT = Path("outputs/frozen-capability-delivery/budget.json")
TASK = ("retainer", "unload_carrier_pick_place", "sliding-retainer-pick-place-v1")
VERSION = "retainer-public-v4-empty-feedback"
SCORING = "retainer-host-v4"
ENTRY = "closed-carrier"
NORMAL = "fixture-normal"
INTERRUPTED = "fixture-interrupted"
DORMANT = "fixture-closed-unstarted"
REAL_USAGE = {"physical_launches": 0, "experiment_actor_entries": 0, "input": 0, "output": 0, "probes": 0}
FIRST_REPORT = "before-recovery.json"


def _loaded():
    return consumer.load(consumer.lookup(*TASK, version=VERSION))


def _configure(batch: Path) -> None:
    batch.mkdir(parents=True)
    parent = read(PARENT)
    assert parent["status"] == "closed" and parent["unresolved_attempts"] == 0
    config = {
        "id": "retainer-capability-host-request-fixture", "test_only": True,
        "parent_budget": str(PARENT), "parent_checkpoint": str(PARENT),
        "project_remaining_at_start": parent["project_remaining"],
        "formal_registration": "outputs/m3-admission/registration/v6/m3-admission.json",
        "physical_allocation": {"registered": 3, "recovery": 1},
        "limits": {"physical_launches": 4, "experiment_actor_entries": 0, "input": 0, "output": 0},
    }
    atomic_json(batch / "physical-config.json", config)
    open_budget.initialize(batch, batch / "physical-config.json")


def _fixture(loaded, request, directory: Path, *, interrupt: bool = False) -> dict:
    """Copy the shape of a terminal v4 receipt and bind a fresh fixture identity."""
    assignment = asdict(request)
    case = directory / request.slot
    case.mkdir(parents=True)
    atomic_json(case / "request.json", assignment)
    (case / "program.py").write_text(loaded.source, encoding="utf-8")
    original = loaded.original_request.with_name("receipt.json")
    source_row = read(original)
    source_run = original.parent.parent / source_row["run_dir"]
    run = case / str(request.seed) / f"run-fixture-{directory.name}-{request.slot}"
    identity = read(source_run / "run.json")
    identity.update(run_id=run.name, seed=request.seed, test_only=True)
    if interrupt:
        identity.update(status="in_progress", finished_at=None)
    atomic_json(run / "run.json", identity)
    atomic_json(run / "episode/reset.json", {"test_only": True})
    steps = run / "episode/steps.jsonl"
    if interrupt:
        steps.write_text(
            '{"step_index":1,"simulator_time_s":0.05}\n'
            '{"step_index":2,"simulator_time_s":0.10}\n'
            '{"step_index":3', encoding="utf-8",
        )
        raise RuntimeError("local fixture disconnected after two committed control steps")

    for name in ("episode/steps.jsonl", "trace/events.jsonl", "source/program.py"):
        destination = run / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_run / name, destination)
    outcome = read(source_run / "outcome.json")
    outcome.update(timing={"wall_s": 0.125}, wall_duration_s=0.125, test_only=True)
    atomic_json(run / "outcome.json", outcome)
    pair = read(source_run / "pair.json")
    pair.update(case_id=request.slot, seed=request.seed, run_id=run.name,
                planned=assignment, sampling=request.sampling, test_only=True)
    atomic_json(run / "pair.json", pair)
    receipt = {
        **source_row, **assignment, "actual_sampling": request.sampling,
        "case_id": request.slot, "run_id": run.name, "run_dir": str(run.relative_to(directory)),
        "wall_s": 0.125, "test_only": True,
    }
    atomic_json(case / "receipt.json", receipt)
    return receipt


def _no_launch(*_args):
    raise AssertionError("This request must not reach the fixture launcher")


def _first(batch: Path) -> None:
    loaded = _loaded()
    known = consumer.host_request(loaded)
    assigned = [
        consumer.make_request(loaded, slot, layout=known.seed, condition=known.condition, entry=ENTRY)
        for slot in (NORMAL, INTERRUPTED, DORMANT)
    ]
    with pytest.raises(ValueError, match=r"incompatible scoring.*retainer-host-v4"):
        consumer.register_requests(loaded, batch, assigned, entry=ENTRY, scoring="incompatible-score")
    assert not (batch / frozen_request.REGISTRATION).exists()
    assert not (batch / open_budget.DISPATCH).exists()
    registration = consumer.register_requests(loaded, batch, assigned, entry=ENTRY, scoring=SCORING)
    assert registration["denominator"] == 3
    assert not (batch / open_budget.DISPATCH).exists()
    normal = consumer.execute(
        loaded, batch, request_id=NORMAL,
        _fixture_launch=lambda request, output: _fixture(loaded, request, output),
    )
    assert normal["task_success"] is True

    with pytest.raises(RuntimeError, match="two committed control steps"):
        consumer.execute(
            loaded, batch, request_id=INTERRUPTED,
            _fixture_launch=lambda request, output: _fixture(loaded, request, output, interrupt=True),
        )
    state = consumer.read_result(loaded, batch, request_id=INTERRUPTED)
    partial = state["attempts"][0]
    assert state["state"] == "awaiting_receipt"
    assert partial["state"] == "launched_no_terminal"
    assert partial["cost"] == {"steps_executed": 2, "simulator_duration_s": 0.1}
    before = open_budget.inspect(batch)
    assert before["physical_launches"] == 2 and before["unresolved_attempts"] == 1
    atomic_json(batch / FIRST_REPORT, {
        "denominator": registration["denominator"], "normal_run_id": normal["run_id"],
        "interrupted": partial, "physical_launches": before["physical_launches"],
        "observed_cost": before["observed_cost"], "consumer_pid": os.getpid(),
    })


def _resume(batch: Path) -> None:
    loaded = _loaded()
    first = read(batch / FIRST_REPORT)
    assert first["consumer_pid"] != os.getpid()
    registration = read(batch / frozen_request.REGISTRATION)
    assert registration["denominator"] == first["denominator"]
    normal = consumer.execute(loaded, batch, request_id=NORMAL, _fixture_launch=_no_launch)
    assert normal["run_id"] == first["normal_run_id"]
    prior = consumer.read_result(loaded, batch, request_id=INTERRUPTED)
    assert prior["attempts"] == [first["interrupted"]]
    with pytest.raises(ValueError, match="reconcile the existing native attempt"):
        consumer.execute(loaded, batch, request_id=INTERRUPTED, _fixture_launch=_no_launch)
    assert open_budget.inspect(batch)["physical_launches"] == first["physical_launches"]

    evidence = batch / "fixture-facility.log"
    evidence.write_text("Test-only supervisor disconnected after emitting two complete control records.\n",
                        encoding="utf-8")
    disposition = batch / "fixture-disposition.json"
    atomic_json(disposition, {
        "status": "facility_failure", "reason": "test-only supervisor disconnected",
        "attempt": first["interrupted"]["case"], "run_id": first["interrupted"]["run_id"],
        "independent_host_failure": evidence.name, "test_only": True,
    })
    recovered = consumer.execute(
        loaded, batch, request_id=INTERRUPTED, facility_evidence=disposition,
        _fixture_launch=lambda request, output: _fixture(loaded, request, output),
    )
    assert recovered["task_success"] is True
    assert recovered["run_id"] != first["interrupted"]["run_id"]
    assert consumer.execute(loaded, batch, request_id=INTERRUPTED, facility_evidence=disposition,
                            _fixture_launch=_no_launch) == recovered
    result = consumer.read_result(loaded, batch, request_id=INTERRUPTED)
    old, replacement = result["attempts"]
    assert result["request_id"] == INTERRUPTED
    assert result["capability_version"] == VERSION
    assert result["scoring_version"] == SCORING
    assert result["state"] == "completed"
    assert old["facility"]["partial_cost"] == first["interrupted"]["cost"]
    assert read(batch / old["case"] / "request.json") == read(batch / replacement["case"] / "request.json")
    assert (batch / old["case"] / "program.py").read_bytes() == (batch / replacement["case"] / "program.py").read_bytes()
    physical = open_budget.inspect(batch)
    assert physical["physical_launches"] == physical["native_run_ids_unique"] == 3
    assert physical["allocations"]["recovery"]["launched"] == 1
    assert physical["unresolved_attempts"] == 1  # The raw journal retains the original aborted trajectory.
    assert physical["observed_cost"]["steps_executed"] == first["observed_cost"]["steps_executed"] + recovered["steps_executed"]
    assert read(batch / frozen_request.REGISTRATION) == registration
    synthetic = {
        "denominator": registration["denominator"], "physical_launches": physical["physical_launches"],
        "recoveries": physical["allocations"]["recovery"]["launched"],
        "observed_cost": physical["observed_cost"], "terminal_requests": 2,
        "closed_unstarted_requests": 1, "unresolved_requests": 0,
    }
    config = read(batch / open_budget.CONFIG)
    atomic_json(batch / "budget.json", {
        "status": "closed", "test_only": True, "parent_budget": config["parent_budget"],
        "project_remaining_at_start": config["project_remaining_at_start"],
        "project_remaining": config["project_remaining_at_start"],
        "synthetic": synthetic, "real_usage": REAL_USAGE,
    })
    with pytest.raises(ValueError, match="settled"):
        consumer.execute(loaded, batch, request_id=DORMANT, _fixture_launch=_no_launch)
    assert consumer.execute(loaded, batch, request_id=NORMAL) == normal
    assert consumer.execute(loaded, batch, request_id=INTERRUPTED) == recovered
    assert open_budget.inspect(batch) == physical
    atomic_json(batch / "report.json", {
        "status": "passed", "evidence_grade": "synthetic_host_request_rehearsal",
        "synthetic": synthetic, "real_usage": REAL_USAGE, "before_recovery": FIRST_REPORT,
        "normal": {"request_id": NORMAL, "run_id": normal["run_id"]},
        "resumed": {"request_id": INTERRUPTED, "run_id": recovered["run_id"], "attempts": result["attempts"]},
        "closed_unstarted": DORMANT, "resumed_consumer_pid": os.getpid(),
        "incompatible_scoring_rejected_before_registration": True,
    })


def test_registered_host_rehearsal(tmp_path):
    """Keep the original denominator, abort cost and terminal identity across processes."""
    destination = os.environ.get("GEOEVO_HOST_REHEARSAL_ROOT")
    batch = Path(destination).resolve() if destination else tmp_path / "fixture-batch"
    _configure(batch)
    for phase in ("first", "resume"):
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), phase, str(batch)],
            capture_output=True, text=True, check=False,
        )
        assert completed.returncode == 0, completed.stderr + completed.stdout
    assert read(batch / "report.json")["status"] == "passed"


def _exit_with_reserved_coordinator(batch: Path) -> None:
    loaded = _loaded()
    known = consumer.host_request(loaded)
    request = consumer.make_request(loaded, NORMAL, layout=known.seed, condition=known.condition, entry=ENTRY)
    consumer.register_requests(loaded, batch, [request], entry=ENTRY, scoring=SCORING)

    def launch(_request, _output, lock_fd):
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "hold", str(batch)],
            pass_fds=(lock_fd,), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        raise RuntimeError("launcher exited before its coordinator wrote a host case")

    with pytest.raises(RuntimeError, match="coordinator wrote"):
        frozen_request.execute(batch, loaded, NORMAL, launch, fixture=True)


def _hold_reservation(batch: Path) -> None:
    """Keep the inherited stage lock open before the coordinator has written a case."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not (batch / "release-coordinator").exists():
        time.sleep(0.02)


def test_inherited_stage_lock_preserves_a_reservation_before_the_case_exists(tmp_path):
    batch = tmp_path / "pre-case"
    _configure(batch)
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "reserve", str(batch)],
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    try:
        loaded = _loaded()
        with pytest.raises(BlockingIOError):
            consumer.execute(loaded, batch, request_id=NORMAL, _fixture_launch=_no_launch)
        status = open_budget.inspect(batch)
        assert status["physical_launches"] == 0
        assert status["cases"][f"physical/{NORMAL}"]["state"] == "reserved_without_proof"
        result = consumer.read_result(loaded, batch, request_id=NORMAL)
        assert result["state"] == "awaiting_receipt"
        assert result["receipt"] is None
    finally:
        (batch / "release-coordinator").touch()


if __name__ == "__main__":
    {
        "first": _first, "resume": _resume,
        "reserve": _exit_with_reserved_coordinator, "hold": _hold_reservation,
    }[sys.argv[1]](Path(sys.argv[2]))
