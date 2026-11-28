"""Offline exercise of the open comparison and its original receipt paths."""

from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.artifacts import atomic_json
from geoevo import (
    frozen_run,
    m3_supplement,
    open_actor,
    open_budget,
    open_compare,
    open_task,
    retainer_report,
    retainer_task,
)
from geoevo.m3_supplement import read


def _config(tmp_path, task=open_task, *, completion_controls=False):
    backend = read(open_actor.DEFAULT_CONFIG)
    backend["backend"] = "offline"
    backend_path = tmp_path / "offline-actor.json"
    atomic_json(backend_path, backend)
    qualified = tmp_path / "offline-qualified-task.json"
    atomic_json(qualified, {
        "passed_task_gate": True,
        "test_only": True,
        "task_version": task.VERSION,
        "response_resolution_m": 0.006 if task is retainer_task else 0.0005,
    })
    root = tmp_path / "comparison"
    if task is retainer_task:
        pilot = Path("configs/geoevo/retainer-pilot.json")
        comparator = Path("configs/geoevo/retainer-compare.json")
    else:
        pilot = open_budget.DEFAULT_CONFIG
        comparator = open_compare.DEFAULT_CONFIG
    if completion_controls:
        pilot_data = read(pilot)
        pilot_data["physical_allocation"].update(initial_complete=12, same_u_empty=12)
        pilot_data["limits"]["physical_launches"] += 24
        pilot = tmp_path / "completion-budget.json"
        atomic_json(pilot, pilot_data)
        comparator_data = read(comparator)
        comparator_data["completion_controls"] = True
        comparator = tmp_path / "completion-comparison.json"
        atomic_json(comparator, comparator_data)
    open_budget.initialize(root, pilot)
    config = open_compare.init(root, comparator, qualified, backend_path)
    return root, config


def _synthetic_run(request, source, output_dir, *, worker_module, profile=None):
    assert worker_module in {open_task.WORKER_MODULE, retainer_task.WORKER_MODULE}
    retainer = worker_module == retainer_task.WORKER_MODULE
    task = retainer_task if retainer else open_task
    if retainer:
        assert request.condition == {"s0": "retained", "s1": "returning"}[request.sampling["group"]]
        assert request.goal == task.GOAL
        assert (request.max_steps, request.timeout_s) == (task.MAX_STEPS, task.TIMEOUT_S)
    case = output_dir / request.slot
    run_id = "run-" + "-".join(case.parts[-7:])
    native = case / f"{request.seed:04d}" / run_id
    episode = native / "episode"
    episode.mkdir(parents=True)
    relative = str(native.relative_to(output_dir))
    assignment = asdict(request)
    atomic_json(case / "request.json", assignment)
    (case / "program.py").write_text(source)
    atomic_json(native / "run.json", {"run_id": run_id, "seed": request.seed, "status": "finalized"})
    if (
        output_dir.name == "attempt-001" and request.slot == "s0-c01"
        and "B2" in output_dir.parts and request.sampling.get("stage") == "common"
    ):
        return None
    compliant = request.sampling["group"] == "s0"
    good = (
        "U1" in request.u or request.u == "routed" or request.q == "free"
        or (request.u == "feedback" and compliant) or (request.u in {"fallback", "indexed"} and not compliant)
    )
    if request.partition == "diagnosis":
        good = request.u == "routed" or "U1" in request.u
    steps = 1 if request.q == "empty" else 2
    if profile is not None:
        good, steps = profile(request, good, steps)
    response = 0.0 if request.q == "empty" else (0.004 if compliant else 0.028)
    outcome = {
        "program_ok": True, "task_success": good, "steps_executed": steps,
        "simulator_duration_s": 0.05 * steps,
        "termination_reason": "task_succeeded" if good else "program_completed",
        "finalization_errors": [],
    }
    evidence = {
        "actual_q": request.q,
        "actual_u": (
            f"{output_dir.parts[output_dir.parts.index('blocks') + 1]}-A-U1"
            if request.partition == "diagnosis" else request.u
        ),
        "q_started": True, "u_started": True, "constraints": [],
        "failure_reason": None if good else "successor_incomplete",
        "failed_phase": None,
        "environment_closed": True,
        "tool_calls": steps,
        "response": response,
    }
    row = {
        **assignment, **outcome, **evidence, "wall_s": 0.001, "status": "completed",
        "case_id": request.slot, "run_dir": relative, "run_id": run_id,
    }
    pair = {
        **evidence, "run_id": run_id, "seed": request.seed, "case_id": request.slot,
        "planned": assignment,
        "host_evaluation": {"endpoint_success": good, "private_field": "private-fixture-value"},
        "public_entry_frames": "episode/public-entry.npz",
        "public_samples": {
            phase: {
                "timestamp_s": 0.05, "end_effector_m": [0.42, 0.01, 0.99],
                "slider_visible_median_m": [0.358, 0.2, 0.15],
                "button_visible_median_m": [0.374, 0.21, 0.15],
            } for phase in ("reset", "before_q", "after_q", "after_u")
        },
        "public_policy_diagnostics": {
            "shallow_hand_height_residual_m": response,
            "button_public_press": [[0.05, 0.008, None, response]],
            "tracking_residuals": [["press", 1, 0.01]],
            "pushes": [{
                "phase": "q", "stroke_command_m": 0.030, "load_s": 0.05, "offload_s": 0.10,
                "offload_cube_m": [0.5, 0.1, 0.02], "hidden_fixture": "private-fixture-value",
            }],
        },
    }
    atomic_json(native / "outcome.json", outcome)
    atomic_json(native / "pair.json", pair)
    (native / "source").mkdir()
    (native / "source/program.py").write_text(source)
    atomic_json(episode / "reset.json", {"test_only": True})
    frames = np.full((1, 1), request.seed)
    np.savez(episode / "public-entry.npz", reset_rgb=frames, reset_depth_m=frames,
             before_q_rgb=frames, before_q_depth_m=frames)
    (episode / "steps.jsonl").write_text("".join(
        json.dumps({"step_index": step, "action": {"movement": step}}) + "\n"
        for step in range(1, steps + 1)
    ))
    atomic_json(case / "receipt.json", row)
    return row


def _source(kind, task=open_task):
    if kind.startswith("Q"):
        return 'def q(report):\n    report["response"] = 0.008\n    return True\n'
    if kind.startswith("U"):
        return task.INITIAL_US["feedback"]
    prior = "common_policy" if kind == "C1" else "previous_policy"
    return f"def run_policy(report):\n    return {prior}(report)\n"


def _packet(root, slot, marker):
    prompt = (root / "actors" / slot / "prompt.txt").read_text()
    return json.loads(next(line for line in prompt.splitlines() if line.startswith(marker)))


@pytest.mark.parametrize("task", [open_task, retainer_task], ids=["button", "retainer"])
def test_complete_offline_comparison_and_recovery(tmp_path, monkeypatch, task):
    use_controls = task is retainer_task
    root, config = _config(tmp_path, task, completion_controls=use_controls)
    assert frozen_run.restore(root) == 0
    monkeypatch.setattr(open_compare, "run", _synthetic_run)
    assert all(
        state["state"] == "pending_complete_freeze"
        for state in open_compare.execute(root, "confirm").values()
    )
    shared = open_compare.execute(root, "shared")
    assert shared["B2"]["unresolved"] == 1
    finished = root / "blocks/B1/shared/development"
    recovered_path = finished / "attempt-001/s0-c01/receipt.json"
    recovered_path.unlink()
    assert open_compare.reconcile(root, finished, "s0-c01")["state"] == "reconciled_native_terminal"
    assert read(recovered_path)["recovered_from_native_terminal"] is True
    assert read(recovered_path)["wall_s"] is None
    panel = root / "blocks/B2/shared/development"
    partial = panel / "attempt-001/s0-c01"
    assert partial.is_dir() and not (partial / "receipt.json").exists()
    held = open_compare.execute(root, "advance")
    assert held["B2"]["state"] == "pending_shared_source"
    assert not (root / "actors/B2-A-Q1").exists()
    assert open_actor.status(root)["submitted_pending_slots"] == []

    dispatch_path = tmp_path / "verified-facility-disposition.json"
    atomic_json(dispatch_path, {
        "status": "facility_failure", "reason": "synthetic host interruption",
        "attempt": str(partial.relative_to(root)),
    })
    open_compare.recover(root, panel, "s0-c01", dispatch_path)
    assert open_compare.execute(root, "shared")["B2"]["unresolved"] == 0
    assert partial.is_dir() and (panel / "attempt-002/s0-c01/receipt.json").is_file()

    for round_index in range(4):
        open_compare.execute(root, "advance")
        state = open_actor.status(root)
        ready = [row for row in state["slots"] if row["state"] == "ready"]
        assert len(ready) == 9
        for row in ready:
            slot, kind = row["slot"], row["kind"]
            assert kind == (
                open_compare.FREE if row["arm"] == "C" else open_compare.STRUCTURED
            )[round_index]
            packet = _packet(root, slot, '{"columns"')
            assert packet["columns"] == list(open_compare.SOURCE_COLUMNS)
            expected_rows = 8 + sum(open_compare.STAGE_COUNTS[:round_index])
            assert len(packet["rows"]) == expected_rows
            evidence = json.dumps(packet)
            assert "private-fixture-value" not in evidence
            assert not any(
                str(seed) in evidence
                for block in config["blocks"].values()
                for partition in block.values()
                for value in partition.values()
                for seed in ([value] if isinstance(value, int) else value)
            )
            assert all(native_group not in evidence for native_group in config["groups"].values())
            if task is retainer_task:
                assert "offload_cube_m" not in evidence and "push_release" in evidence
                assert "[0.5, 0.1, 0.02]" in evidence
            assert len((root / "actors" / slot / "prompt.txt").read_bytes()) <= config["actor"]["max_input_bytes"]
            if slot == "B1-A-Q1":
                open_actor.reserve_offline(root, slot, f"offline-{slot}")
                assert open_compare.execute(root, "advance", ["B1"])["B1"]["arms"]["A"]["state"] == "submitted_no_terminal"
                assert not (root / "blocks/B1/A/development/Q1").exists()
                assert not (root / "actors/B1-A-U1").exists()
            open_actor.record_offline(
                root, slot, dispatch=f"offline-{slot}",
                source=("import os" if slot == "B3-B-Q2" else _source(kind, task) + "\n# " + "x" * 7000),
                usage=(None if slot == "B1-A-Q1" else {"input": 1008, "output": 75}),
            )
    learned = open_compare.execute(root, "advance")
    assert all(arm["state"] == "development_complete" for results in learned.values() for arm in results["arms"].values())
    for block in config["blocks"]:
        for arm in "AB":
            intermediate = read(root / "blocks" / block / arm / "after-u1/finalist.json")
            assert len(intermediate["source_receipts"]) == 18
        assert all(
            item.startswith("Q1-")
            for item in _packet(root, f"{block}-A-U1", '{"operator"')["signal"]
        )
        assert all(
            item.startswith("common-")
            for item in _packet(root, f"{block}-B-U1", '{"operator"')["signal"]
        )
        assert all(
            item.startswith("U1-")
            for item in _packet(root, f"{block}-A-Q2", '{"operator"')["signal"]
        )
        assert all(
            item.startswith("Q1-")
            for item in _packet(root, f"{block}-B-Q2", '{"operator"')["signal"]
        )
        assert all(
            item.startswith("Q2-")
            for item in _packet(root, f"{block}-A-U2", '{"operator"')["signal"]
        )
        assert all(
            item.startswith("U1-")
            for item in _packet(root, f"{block}-B-U2", '{"operator"')["signal"]
        )
    assert read(root / "actors/B3-B-Q2/candidate.json")["status"] == "invalid_source"
    assert len(read(root / "blocks/B3/B/development/Q2/schedule.json")) == 2
    assert all(
        row["sampling"]["fallback"]
        for row in read(root / "blocks/B3/B/development/Q2/schedule.json")
    )
    assert open_actor.status(root)["offline_exercise"]["terminal_unmetered_upper"]["input"] >= 50000
    with pytest.raises(ValueError, match="already received"):
        open_actor.record_offline(root, "B1-A-Q1", dispatch="offline-B1-A-Q1", source=_source("Q1"))

    frozen = open_compare.execute(root, "freeze")
    assert all(arm["state"] == "frozen" for block in frozen.values() for arm in block["arms"].values())
    confirmation = open_compare.execute(root, "confirm")
    assert all(block["state"] == "completed" and not block["meets_progress"] for block in confirmation.values())
    assert all(len(block["paired"]) == 4 for block in confirmation.values())
    diagnosis = open_compare.execute(root, "diagnose")
    assert all(block["state"] == "completed" and len(block["pairs"]) == 4 for block in diagnosis.values())
    extra = Counter()
    for block in config["blocks"]:
        manifest = read(root / "blocks" / block / "A/diagnosis/manifest.json")
        assert manifest["same_new_u"] == f"{block}-A-U1"
        assert manifest["structures"]["before"]["q"] != manifest["structures"]["after"]["q"]
        assert len(manifest["same_cross_table"]) == 18
        for pair in diagnosis[block]["pairs"]:
            assert pair["matched_public_pretrial"]
            assert pair["identical_actions"] is False
            assert {data["actual_u"] for data in pair["roles"].values()} == {manifest["same_new_u"]}
            assert all(data["new_u_reached"] for data in pair["roles"].values())
        assert diagnosis[block]["denominator"] == 8
        if use_controls:
            directory = root / "blocks" / block
            for role, file, phase, allocation in (
                ("initial_complete", "shared/initial-complete/control.json", confirmation, "initial_complete"),
                ("always_empty", "A/diagnosis/always-empty/control.json", diagnosis, "same_u_empty"),
            ):
                comparison = phase[block]["evidence"]
                control = read(directory / file)
                assert comparison["roles"][role]["expected"] == 4
                assert comparison["roles"][role]["observed"] == 4
                if control["shared_role"]:
                    assert any(value["shared_run"] == 4 for value in comparison["comparisons"].values())
                else:
                    extra[allocation] += 4
    dispatch = read(root / open_budget.DISPATCH)
    counts = dict(Counter(entry["allocation"] for entry in dispatch.values()))
    assert counts == {
        "shared": 24, "learning": 144, "selection": 36,
        "confirmation": 36, "diagnosis": 24, "recovery": 1,
        **extra,
    }
    open_compare.execute(root, "advance")
    open_compare.execute(root, "confirm")
    assert read(root / open_budget.DISPATCH) == dispatch
    accounting = open_actor.status(root)
    assert accounting["entered_calls"] == 0
    assert accounting["offline_exercise"]["entered_calls"] == 36
    output = os.environ.get("GEOEVO_OPEN_ENGINEERING_RECEIPT")
    if output:
        atomic_json(Path(output), {
            "status": "passed", "fixture": "synthetic offline receipts; no simulator worker or model invoked",
            "simulator": {"actual_launches": 0, "synthetic_dispatch_by_allocation": counts},
            "actor": {key: value for key, value in accounting.items() if key != "slots"},
            "task_version": config["task_version"],
            "slot_budget": {"max_steps": config["max_steps"], "timeout_s": config["timeout_s"]},
            "response_resolution_m": config["response_resolution_m"],
            "confirmation_by_block": {
                name: {key: result[key] for key in ("arms", "A_net_complete_successes", "meets_progress")}
                for name, result in confirmation.items()
            },
            "same_data_by_block": {
                name: {key: result[key] for key in ("denominator", "results")}
                for name, result in diagnosis.items()
            },
            "checks": [
                "three blocks and equal stage counts", "same field access and arrival order",
                "A bidirectional objectives and B independent objectives", "private data exclusion",
                "C previous complete program reuse", "invalid source fallback and billing",
                "reserved model entry and facility recovery", "native receipt reconciliation without relaunch",
                "raw matching and full freeze barrier",
                "held-new-U real-path replay protocol via synthetic receipts", "repeat scheduling no-op",
            ],
        })


def test_initial_backup_can_mix_with_new_control_above_calibrated_resolution():
    def cell(seed, group, u, response, success):
        return {
            "partition": "development", "sampling": {"group": group}, "seed": seed,
            "verified": True, "q": "shallow", "u": u, "actual_q": "shallow", "actual_u": u,
            "q_started": True, "u_started": True, "response": response,
            "task_success": success, "program_ok": True, "constraints": [],
            "steps_executed": 2, "max_steps": 900,
        }
    cells = [
        cell(1, "s0", "fallback", 0.001, True), cell(1, "s0", "U1", 0.001, False),
        cell(2, "s1", "fallback", 0.008, False), cell(2, "s1", "U1", 0.008, True),
    ]
    pools = {"shallow": "q"}, {"strong": "u", "fallback": "u", "U1": "u"}
    scored = open_compare._supported_routes(cells, *pools, 0.0005)
    assert scored[0].route.low == "fallback" and scored[0].route.high == "U1"
    for row in cells[2:]:
        row["response"] = 0.001 + 1e-12
    scored = open_compare._supported_routes(cells, *pools, 0.0005)
    assert len(scored) == 2 and all(item.route.high is None for item in scored)
    assert all(item.route.low != "strong" for item in scored)


def test_free_policy_can_call_two_older_frozen_programs():
    task = SimpleNamespace(
        SHARED_FREE_SOURCE="def run_policy(report):\n    report.append('base')\n    return True",
        compile_free=lambda source: source,
    )
    sources = {
        "C1": "def run_policy(report):\n    report.append('one')\n    return previous_policy(report)",
        "C2": "def run_policy(report):\n    report.append('two')\n    return previous_policy(report)",
        "C3": "def run_policy(report):\n    report.append('three')\n    return policy_c1(report) and previous_policy(report)",
    }
    scope = {}
    exec(open_compare._compile_free(task, sources, "C3"), scope)
    result = []
    assert scope["run_policy"](result) is True
    assert result == ["three", "one", "base", "two", "one", "base"]


def test_live_init_requires_real_independent_panel_and_exact_qualified_start(tmp_path):
    report = tmp_path / "task-quality.json"
    atomic_json(report, {"status": "qualified", "response_resolution_m": 0.0005})
    with pytest.raises(ValueError, match="qualified task evidence"):
        open_compare.init(tmp_path / "out", open_compare.DEFAULT_CONFIG, report)
    atomic_json(report, {"passed_task_gate": True, "response_resolution_m": 0.0005})
    with pytest.raises(ValueError, match="original frozen registration and schedule"):
        open_compare.init(tmp_path / "out", open_compare.DEFAULT_CONFIG, report)
    registration = tmp_path / "registration.json"
    schedule = tmp_path / "schedule.json"
    source_config = read(Path("configs/geoevo/open-task-development-v2.json"))
    stage = next(iter(source_config["stages"]))
    atomic_json(registration, {**source_config, "active_stage": stage})
    requests = open_compare.planned_requests(
        source_config, stage, goal=open_task.GOAL, version=open_task.VERSION,
    )
    atomic_json(schedule, [asdict(item) for item in requests])
    atomic_json(report, {
        "passed_task_gate": True, "response_resolution_m": 0.0005,
        "id": source_config["id"], "stage": stage, "registration": str(registration),
        "schedule": str(schedule), "source_summary_matches": True,
        "denominator": len(requests), "verified": len(requests),
    })
    starting = tmp_path / "frozen-source/strong.py"
    starting.parent.mkdir()
    starting.write_text("wrong current parent")
    with pytest.raises(ValueError, match="current frozen starting program"):
        open_compare.init(tmp_path / "out", open_compare.DEFAULT_CONFIG, report)
    starting.write_text(open_task.compile_free(open_task.SHARED_FREE_SOURCE))
    changed = read(open_compare.DEFAULT_CONFIG)
    changed["groups"] = {"s0": "very-compliant", "s1": "very-stiff"}
    changed_path = tmp_path / "different-physical-conditions.json"
    atomic_json(changed_path, changed)
    with pytest.raises(ValueError, match="physical conditions differ"):
        open_compare.init(tmp_path / "out", changed_path, report)
    changed["groups"] = read(open_compare.DEFAULT_CONFIG)["groups"]
    changed["max_steps"] = open_task.MAX_STEPS + 1
    atomic_json(changed_path, changed)
    with pytest.raises(ValueError, match="request limits differ"):
        open_compare.init(tmp_path / "out", changed_path, report)
    with pytest.raises(ValueError, match="native evidence does not reproduce"):
        open_compare.init(tmp_path / "out", open_compare.DEFAULT_CONFIG, report)
    assert not (tmp_path / "out/registration.json").exists()


def test_retainer_live_binding_recomputes_report_and_locks_worker(tmp_path, monkeypatch):
    panel = tmp_path / "independent"
    registered = read(Path("configs/geoevo/retainer-development-independent.json"))
    stage = "development-independent"
    requests = m3_supplement.register(registered, stage, panel)
    acceptance = panel / "task-quality.json"
    fixture = {
        "id": registered["id"], "stage": stage,
        "registration": str(panel / "registration.json"), "schedule": str(panel / "schedule.json"),
        "denominator": len(requests), "verified": len(requests), "source_summary_matches": True,
        "passed_task_gate": True, "response_resolution_m": 0.006, "task_version": retainer_task.VERSION,
    }
    atomic_json(acceptance, fixture)
    comparator = Path("configs/geoevo/retainer-compare.json")
    monkeypatch.setattr(retainer_report, "report", lambda directory: {**fixture, "response_resolution_m": 0.009})
    with pytest.raises(ValueError, match="does not reproduce"):
        open_compare.init(tmp_path / "out", comparator, acceptance)
    monkeypatch.setattr(retainer_report, "report", lambda directory: fixture)
    worker = panel / "frozen-source" / f"{retainer_task.WORKER_MODULE}.py"
    original = worker.read_bytes()
    worker.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="differs from the qualified physical worker"):
        open_compare.init(tmp_path / "out", comparator, acceptance)
    worker.write_bytes(original)
    # This unit-test fixture substitutes the native recomputation; the live
    # retainer gate uses the original native outcomes and must pass independently.
    root = tmp_path / "out"
    config = open_compare.init(root, comparator, acceptance)
    assert config["groups"] == {"s0": "retained", "s1": "returning"}
    assert config["response_resolution_m"] == 0.006
    assert (root / "starting-program.py").read_bytes() == (panel / "frozen-source/strong.py").read_bytes()


def test_normal_cli_rejects_synthetic_physical_dispatch(tmp_path, monkeypatch):
    import sys

    root, _ = _config(tmp_path)
    monkeypatch.setattr(sys, "argv", ["open_compare", "shared", "--output-root", str(root)])
    with pytest.raises(SystemExit) as stopped:
        open_compare.main()
    assert stopped.value.code == 2
    assert not (root / open_budget.DISPATCH).exists()
