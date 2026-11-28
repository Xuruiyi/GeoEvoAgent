"""Replay one parent-bound comparison using only local provider and physics fixtures."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from test_open_compare import _packet, _source, _synthetic_run

from cap_harness.artifacts import atomic_json
from geoevo import open_actor, open_budget, open_compare, retainer_task
from geoevo import open_actor_ledger as ledger
from geoevo import open_actor_provider as provider
from geoevo.experiments import ExperimentRequest
from geoevo.frozen_capability import load_fixture_selection
from geoevo.m3_supplement import read

PARENT = Path("outputs/framework-integration-pilot/budget.json")
HISTORY = Path("outputs/m3-admission/comparison")
BOUNDS = {"calls": 1, "input": 50_000, "output": 10_000}
USAGE = {"input": 4_000, "output": 2_200, "reasoning_output": 1_600, "cached_input": 1_500}
DISCONNECTED = "B1-A-U1"
PHYSICAL_ALLOCATIONS = {"three_arm": 264, "initial_completion": 12, "empty_completion": 12, "facilities": 2}


class LocalProvider:
    """Save fixture terminal receipts before disconnecting so a fresh client can look them up."""

    def __init__(self, comparison: Path):
        self.comparison = comparison
        self.directory = comparison.parent / "local-provider"
        self.lookups = []

    def __call__(self, config, operation, **packet):
        contract = provider.contract(config)
        if operation == "capabilities":
            return {**contract, **dict.fromkeys(provider.REQUIRED_CAPABILITIES, True)}
        submission = packet["submission"]
        path = self.directory / f"{submission}.json"
        if operation == "lookup":
            self.lookups.append(submission)
            return read(path)
        assert operation == "submit" and not path.exists()
        slot = next(
            dispatch.parent for dispatch in (self.comparison / "actors").glob("*/dispatch.json")
            if read(dispatch)["submission"] == submission
        )
        assert (slot / "submitted-prompt.txt").read_text() == packet["prompt"]
        kind = read(slot / "slot.json")["kind"]
        result = {
            **contract, **packet, "state": "terminal", "entered_calls": 1, "usage": USAGE,
            "source": _source(kind, retainer_task),
        }
        atomic_json(path, result)
        if slot.name == DISCONNECTED:
            raise provider.TransportError("Local fixture disconnected after preserving its terminal result")
        return result


def _profile(request, success, steps):
    group = request.sampling["group"]
    if request.sampling.get("stage") == "common" and (request.q, request.u) == ("short_release", "indexed"):
        return True, 2
    if request.u.endswith("-U1"):
        return request.q != "empty" or group == "s0", 1 if request.q.endswith("-Q1") else 3
    return success, steps


def _physical_fixture(request, source, output_dir, *, worker_module):
    result = _synthetic_run(request, source, output_dir, worker_module=worker_module, profile=_profile)
    if result is None:
        case = output_dir / request.slot
        native, = case.glob("*/run-*")
        atomic_json(native / "run.json", {**read(native / "run.json"), "status": "in_progress", "test_only": True})
        atomic_json(native / "episode/reset.json", {"test_only": True})
        (native / "episode/steps.jsonl").write_text(
            '{"step_index":1,"simulator_time_s":0.05}\n{"step_index":2,"simulator_time_s":0.10}\n'
        )
    return result


def _configure(batch: Path):
    batch.mkdir(parents=True, exist_ok=False)
    parent = read(PARENT)
    assert parent["status"] == "closed" and parent["unresolved_attempts"] == 0
    balance = parent["project_remaining"]
    physical = {
        "id": "frozen-capability-local-fixture", "test_only": True,
        "parent_checkpoint": str(PARENT), "parent_budget": str(PARENT),
        "project_remaining_at_start": balance,
        "limits": {"physical_launches": sum(PHYSICAL_ALLOCATIONS.values())},
        "physical_allocation": PHYSICAL_ALLOCATIONS,
        "formal_registration": "outputs/m3-admission/registration/v6/m3-admission.json",
    }
    atomic_json(batch / "physical-config.json", physical)
    open_budget.initialize(batch, batch / "physical-config.json")
    ledger_path = batch / "actor-ledger-registration.json"
    atomic_json(ledger_path, {
        "schema": 1, "test_only": True, "limits": ledger.LIMITS, "allocations": ledger.ALLOCATIONS,
        "parent_budget": str(PARENT.resolve()),
        "project_remaining_at_start": {name: balance[key] for name, key in ledger.PROJECT_FIELDS.items()},
        "journals": {name: name for name in ledger.ALLOCATIONS},
    })
    atomic_json(batch / "budget.json", {"status": "active", "test_only": True})
    actor = {
        **read(open_actor.DEFAULT_CONFIG),
        "backend": open_actor.FIXTURE, "model": "local-fixture-no-model",
        "batch_ledger": str(ledger_path), "batch_allocation": "learning",
        "provider": {"identity": "frozen-capability-local-fixture", "bounds": BOUNDS},
    }
    compare = {**read(Path("configs/geoevo/retainer-compare.json")), "completion_controls": True,
               "workers": 2, "block_workers": 1}
    acceptance = {"test_only": True, "passed_task_gate": True, "task_version": retainer_task.VERSION,
                  "response_resolution_m": 0.006}
    actor_path, task_path, compare_path = (batch / name for name in ("actor.json", "task.json", "comparison.json"))
    for path, contents in ((actor_path, actor), (task_path, acceptance), (compare_path, compare)):
        atomic_json(path, contents)
    root = batch / "learning"
    with pytest.raises(ValueError, match="qualified task evidence"):
        atomic_json(task_path, {**acceptance, "test_only": False})
        open_compare.init(root, compare_path, task_path, actor_path)
    atomic_json(task_path, acceptance)
    config = open_compare.init(root, compare_path, task_path, actor_path)
    return root, ledger_path, config, balance


def _historical_timing() -> dict:
    arms = {}
    for arm in "AB":
        proposal = HISTORY / f"actors/B1-{arm}-u/dispatch.json"
        native = HISTORY / f"blocks/B1/{arm}/development/new-q-s0-B1-{arm}-q-feedback"
        run = native.parent / read(native / "receipt.json")["run_dir"] / "run.json"
        submitted = read(proposal)["started_at_utc"]
        finished = read(run)["finished_at"]
        prompt = proposal.with_name("submitted-prompt.txt").read_text()
        includes_q_result = any(
            row["q"] == f"B1-{arm}-q"
            for row in json.JSONDecoder().raw_decode(prompt.split(
                "are unavailable at runtime. Each row is one observed complete-request attempt.\n", 1
            )[1])[0]
        )
        after = datetime.fromisoformat(submitted) > datetime.fromisoformat(finished)
        assert after == includes_q_result == (arm == "A")
        arms[arm] = {
            "u_dispatch": str(proposal), "q_native_run": str(run), "u_submitted_at": submitted,
            "q_finished_at": finished, "u_has_observed_own_q": includes_q_result,
        }
    return {"evidence_grade": "historical_native_and_actor_receipts", "arms": arms}


def _objective_timing(root: Path) -> dict:
    expected = {"A": {"U1": "Q1", "Q2": "U1", "U2": "Q2"},
                "B": {"U1": "common", "Q2": "Q1", "U2": "U1"}}
    results = {}
    for arm, stages in expected.items():
        results[arm] = {}
        for kind, previous in stages.items():
            slot = f"B1-{arm}-{kind}"
            signal = _packet(root, slot, '{"operator"')["signal"]
            assert signal and all(item.startswith(f"{previous}-") for item in signal)
            results[arm][kind] = {"signals_from": previous, "signals": signal,
                                  "prompt": f"learning/actors/{slot}/submitted-prompt.txt"}
    return {"evidence_grade": "synthetic_interface_exercise", "arms": results}


def _reserve_and_release(batch: Path) -> dict:
    case = batch / "never-started-fixture"
    subprocess.run([
        sys.executable, "-c",
        "from pathlib import Path; from geoevo import open_budget; import sys; "
        "p=Path(sys.argv[1]); open_budget.admit(p.parent, 'facilities', [p])",
        str(case),
    ], check=True)
    held = open_budget.inspect(batch)
    assert held["physical_launches"] == 0 and held["launch_exposure_upper_bound"] == 1
    assert held["cases"][case.name]["state"] == "reserved_without_proof"
    open_budget.release_unsubmitted(batch, case)
    released = open_budget.inspect(batch)
    assert released["launch_exposure_upper_bound"] == 0 and released["cases"][case.name]["state"] == "unsubmitted"
    return {"held_before_start": 1, "released_without_start": 1, "remaining_held": 0, "case": case.name}


def _comparison(root: Path, ledger_path: Path) -> tuple[dict, dict]:
    def phase(name, blocks=None):
        return open_compare.execute(root, name, blocks, fixture_worker=_physical_fixture)

    batch = root.parent
    assert set(phase("confirm")["B1"].values()) == {"pending_complete_freeze"}
    with pytest.raises(ValueError, match="explicitly injected physical receipt writer"):
        open_compare.execute(root, "shared", ["B1"])
    assert not (batch / open_budget.DISPATCH).exists()
    dispatch_reserve = _reserve_and_release(batch)
    shared = phase("shared")
    assert shared["B2"]["denominator"] == 8 and shared["B2"]["unresolved"] == 1
    interrupted = root / "blocks/B2/shared/development"
    old = interrupted / "attempt-001/s0-c01"
    partial_path = old.relative_to(batch).as_posix()
    interim = open_budget.inspect(batch)
    assert interim["cases"][partial_path]["state"] == "launched_no_terminal"
    native, = old.glob("*/run-*")
    partial_cost = open_budget.partial_cost(native)
    assert partial_cost == {"steps_executed": 2, "simulator_duration_s": 0.10}
    assert phase("advance", ["B2"])["B2"]["state"] == "pending_shared_source"
    disposition = batch / "fixture-facility-disposition.json"
    atomic_json(disposition, {"status": "facility_failure", "test_only": True,
                              "reason": "local fixture stopped after writing two complete control records",
                              "attempt": old.relative_to(root).as_posix()})
    recovery = open_compare.recover(root, interrupted, "s0-c01", disposition)
    resumed = phase("shared", ["B2"])["B2"]
    assert resumed["denominator"] == 8 and resumed["unresolved"] == 0
    new = interrupted / "attempt-002/s0-c01"
    assert read(old / "request.json") == read(new / "request.json")
    assert (old / "program.py").read_bytes() == (new / "program.py").read_bytes()
    assert read(new / "receipt.json")["run_id"] != native.name
    settled = open_budget.inspect(batch)
    assert settled["physical_launches"] == 25 and settled["cases"][new.relative_to(batch).as_posix()]["allocation"] == "facilities"
    assert settled["observed_cost"]["steps_executed"] == interim["observed_cost"]["steps_executed"] + read(new / "receipt.json")["steps_executed"]
    dispatch_reserve["interruption"] = {
        "registered_denominator_before": shared["B2"]["denominator"],
        "registered_denominator_after": resumed["denominator"],
        "unresolved_slots_before": shared["B2"]["unresolved"],
        "unresolved_slots_after": resumed["unresolved"],
        "partial_cost_preserved": partial_cost,
        "original_attempt": partial_path,
        "recovery_attempt": new.relative_to(batch).as_posix(),
        "physical_recovery_registration": recovery,
        "original_native_run": interim["cases"][partial_path]["run"],
        "recovery_evidence": (interrupted / "recovery/s0-c01.json").relative_to(batch).as_posix(),
    }

    fixture = LocalProvider(root)
    dispatches = []
    for round_index in range(4):
        phase("advance")
        sent = open_actor.dispatch_ready(root, workers=1, fixture_transport=fixture)
        assert sent["status"] == "dispatched" and len(sent["dispatches"]) == 9
        dispatches.append({slot: row["dispatch"] for slot, row in sent["dispatches"].items()})
        if round_index != 1:
            assert all(row["status"] == "completed" for row in sent["dispatches"].values())
            continue
        normal = sent["dispatches"]["B1-B-U1"]
        assert normal["status"] == "completed" and normal["usage"] == USAGE
        pending = sent["dispatches"][DISCONNECTED]
        assert pending["status"] == "submitted"
        assert phase("advance", ["B1"])["B1"]["arms"]["A"]["state"] == "submitted_no_terminal"
        path = root / "actors" / DISCONNECTED
        with pytest.raises(ValueError, match="no terminal receipt"):
            open_actor.source(path)
        before = open_actor.batch_status(ledger_path, fixture=True)
        assert before["inflight_upper"] == BOUNDS
        fixture = LocalProvider(root)
        recovered = open_actor.reconcile(root, DISCONNECTED, fixture_transport=fixture)
        original = pending["dispatch"]
        assert recovered["dispatch"] == original and recovered["status"] == "completed"
        assert fixture.lookups == [original] and recovered["usage"] == USAGE
        assert open_actor.source(path) == _source("U1", retainer_task)
        after = open_actor.batch_status(ledger_path, fixture=True)
        assert not any(after["inflight_upper"].values())
        used = {channel: after["measured"][channel] - before["measured"][channel] for channel in provider.CHANNELS}
        release = {channel: BOUNDS[channel] - used[channel] for channel in provider.CHANNELS}
        assert used == {"calls": 1, "input": USAGE["input"], "output": USAGE["output"]}
        assert all(before["total_upper"][channel] - after["total_upper"][channel] == release[channel]
                   for channel in provider.CHANNELS)
        actor_recovery = {
            "normal_terminal": "learning/actors/B1-B-U1/receipt.json",
            "original_dispatch": original, "recovered_dispatch": recovered["dispatch"],
            "registered_billing_upper": BOUNDS, "held_during_disconnect": before["inflight_upper"],
            "actual_measured_increase": used, "released_unused_upper": release,
            "remaining_inflight_upper": after["inflight_upper"],
            "original_slot": f"learning/actors/{DISCONNECTED}", "lookup_identities": fixture.lookups,
        }
        # Use a repeated advance at the next round to confirm registration is idempotent.
        phase("advance")
    assert {row["state"] for block in phase("advance").values() for row in block["arms"].values()} == {"development_complete"}
    assert len({identity for round_ids in dispatches for identity in round_ids.values()}) == 36
    assert len(list(fixture.directory.glob("*.json"))) == 36
    frozen = phase("freeze")
    confirmation = phase("confirm")
    diagnosis = phase("diagnose")
    assert {row["state"] for block in frozen.values() for row in block["arms"].values()} == {"frozen"}
    assert all(block["state"] == "completed" for block in [*confirmation.values(), *diagnosis.values()])
    assert all(block["evidence"]["roles"]["initial_complete"]["observed"] == 4 for block in confirmation.values())
    assert all(block["evidence"]["roles"]["always_empty"]["observed"] == 4 for block in diagnosis.values())
    actor_recovery["submitted_slots"] = dispatches
    dispatch_reserve["confirmation"] = {name: values["arms"] for name, values in confirmation.items()}
    dispatch_reserve["selection"] = frozen
    return actor_recovery, dispatch_reserve


def _settle(batch, comparison, ledger_path, config, balance, actor_recovery, physical_recovery):
    raw_dispatch = read(batch / open_budget.DISPATCH)
    physical = open_budget.inspect(batch)
    actor = open_actor.batch_status(ledger_path, fixture=True)
    actor_status = open_actor.status(comparison)
    with pytest.raises(ValueError, match="fixture accounting"):
        open_actor.batch_status(ledger_path)
    scopes = {"three_arm": 264, "initial_completion": 12, "empty_completion": 12, "facilities": 1}
    counts = {name: value["launched"] for name, value in physical["allocations"].items()}
    assert counts == scopes
    assert not (comparison / open_budget.DISPATCH).exists()
    assert physical["states"] == {"terminal": sum(counts.values()) - 1, "launched_no_terminal": 1, "unsubmitted": 1}
    interrupted = physical_recovery["interruption"]
    old = interrupted["original_attempt"]
    replacement = interrupted["recovery_attempt"]
    assert physical["cases"][old]["state"] == "launched_no_terminal"
    assert physical["cases"][replacement]["state"] == "terminal"
    assert read(batch / interrupted["recovery_evidence"]) == [interrupted["physical_recovery_registration"]]
    assert physical["resets_with_receipt"] == physical["native_run_ids_unique"] == sum(counts.values())
    assert actor["measured"] == {"calls": 36, "input": 36 * USAGE["input"], "output": 36 * USAGE["output"]}
    assert all(not any(actor[field].values()) for field in ("inflight_upper", "terminal_unmetered_upper"))
    assert not actor["bound_violations"]
    assert actor_status["real_submitted_slots"] == actor_status["entered_calls"] == 0
    assert actor_status["real_model_usage"] == {"input": 0, "output": 0}

    # The raw worker is still interrupted. Its approved same-slot replacement closes the coordinator case.
    # Keep the partial trajectory and the historical raw state alongside the settlement decision.
    physical_recovery["interruption"]["disposition"] = "facility_failure_recovered"
    combined = {
        "id": "frozen-capability-local-fixture",
        "status": "closed",
        "test_only": True,
        "parent_budget": str(PARENT),
        "project_remaining_at_start": balance,
        "project_remaining": balance,
        "real": {"physical_launches": 0, "experiment_actor_entries": 0, "probes": 0, "input": 0, "output": 0},
        "synthetic": {
            "physical": {
                "launches": physical["physical_launches"], "closed_attempts": sum(counts.values()),
                "terminal_receipts": physical["states"]["terminal"], "recoveries": counts["facilities"],
                "unresolved": 0, "reserved": 0, "released_unused_batch_authority": 1,
                "allocations": counts,
                "cost_including_interrupted": {key: round(value, 6) for key, value in physical["observed_cost"].items()},
                "raw_status": "physical-status.json",
                "recovery": physical_recovery,
            },
            "actor": {
                "measured": actor["measured"], "allocations": actor["allocations"],
                "remaining_inflight_upper": actor["inflight_upper"],
                "terminal_unmetered_upper": actor["terminal_unmetered_upper"],
                "released_unused_learning_authority": actor["allocations"]["learning"]["remaining_uncommitted"],
                "recovery": actor_recovery,
            },
        },
    }
    with ledger.lock(ledger_path), open_budget._lock(batch):
        assert open_budget.inspect(batch) == physical
        assert open_actor.batch_status(ledger_path, fixture=True) == actor
        atomic_json(batch / "physical-status.json", physical)
        atomic_json(batch / "budget.json", combined)

    path = comparison / "blocks/B1/after-close"
    request = ExperimentRequest("fixture-must-not-start")
    with pytest.raises(ValueError, match="must be active") as after_close_physical:
        open_compare._panel(
            comparison, {**config, "_fixture_worker": _physical_fixture}, retainer_task,
            path, "learning", [(request, "pass")],
        )
    with pytest.raises(ValueError, match="must be active") as after_close_actor:
        open_actor.dispatch_ready(comparison, fixture_transport=LocalProvider(comparison))
    assert read(batch / open_budget.DISPATCH) == raw_dispatch
    assert open_actor.batch_status(ledger_path, fixture=True) == actor
    assert open_actor.reconcile(
        comparison, DISCONNECTED, fixture_transport=LocalProvider(comparison),
    )["dispatch"] == actor_recovery["original_dispatch"]
    return combined, {"physical_rejected": str(after_close_physical.value),
                      "actor_rejected": str(after_close_actor.value), "existing_receipt_reconciles": True}


def test_parent_bound_frozen_rehearsal(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A fixture rehearsal invoked a real backend")

    monkeypatch.setattr(open_compare, "run", forbidden)
    monkeypatch.setattr(provider, "request", forbidden)
    path = os.environ.get("GEOEVO_FROZEN_REHEARSAL_ROOT")
    batch = (Path(path) if path else tmp_path / "fixture-batch").resolve()
    comparison, ledger_path, config, balance = _configure(batch)
    # The ordinary CLI refuses test-only qualification even when its synthetic report is affirmative.
    refused = subprocess.run([
        sys.executable, "-m", "geoevo.open_compare", "shared", "--output-root", str(comparison),
    ], capture_output=True, text=True, check=False)
    assert refused.returncode == 2 and "Synthetic qualification is restricted" in refused.stderr
    assert open_actor.capabilities(comparison)["admitted"] is False
    assert not (batch / open_budget.DISPATCH).exists()

    actor_recovery, physical_recovery = _comparison(comparison, ledger_path)
    combined, closing = _settle(batch, comparison, ledger_path, config, balance, actor_recovery, physical_recovery)
    timing = {"v6_B1": _historical_timing(), "newer_comparator_B1": _objective_timing(comparison)}
    loaded = load_fixture_selection(comparison, "B1", "A")
    assert loaded["version"] == "compiled" and loaded["accepted_finalist"] is True
    assert loaded["executable"] is False
    source_file = Path(loaded["source_path"])
    assert loaded.pop("source").encode() == source_file.read_bytes()
    for field in ("source_path", "selection_receipt"):
        loaded[field] = Path(loaded[field]).relative_to(batch).as_posix()
    loaded["manifest"] = source_file.with_name("manifest.json").relative_to(batch).as_posix()
    loaded["actor_receipt"] = f"learning/actors/{DISCONNECTED}/receipt.json"
    loaded["actor_response"] = f"learning/actors/{DISCONNECTED}/response.json"
    report = {
        "status": "passed", "evidence_grade": "synthetic_interface_exercise",
        "ledger": "budget.json", "actual": combined["real"],
        "synthetic": {
            "physical_launches": combined["synthetic"]["physical"]["launches"],
            "physical_recoveries": combined["synthetic"]["physical"]["recoveries"],
            "physical_cost": combined["synthetic"]["physical"]["cost_including_interrupted"],
            "actor_measured": combined["synthetic"]["actor"]["measured"],
            "actor_recovery": actor_recovery,
        },
        "timing": timing, "close_checks": closing, "frozen_consumer": loaded,
        "real_eligibility": {"eligible": False, "normal_cli": refused.stderr.splitlines()[-1]},
    }
    atomic_json(batch / "report.json", report)
