from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from test_alignment_score import _fixture, _frame

from cap_harness.artifacts import atomic_json
from geoevo import alignment_schedule, alignment_study
from geoevo.alignment_observations import read_camera
from geoevo.alignment_score import evaluate
from geoevo.experiments import ExperimentRequest
from geoevo.m3_supplement import read

REPO = Path(__file__).resolve().parents[1]


def _case(root, stage, assignment, *, missing_depth=False, rejected_program=False):
    request = ExperimentRequest(**assignment)
    run_id = f"run-fixture-{request.slot}"
    case = root / stage / request.slot
    relative = Path(request.slot, f"{request.seed:04d}", run_id)
    run = root / stage / relative
    (run / "episode").mkdir(parents=True)
    (run / "source").mkdir()
    source = alignment_study._program_path(root, request).read_bytes()
    for path in (case / "program.py", run / "source/program.py"):
        path.write_bytes(source)

    initial, final, runtime = _fixture(request.goal)
    diagnostics = runtime["policy_diagnostics"]
    calibration = np.array([[1000., 0., 150.], [0., 1000., 150.], [0., 0., 1.]])
    pose = np.eye(4)
    sign = -1 if request.condition == "negative" else 1
    diagnostics["commands"][0]["action"] = request.u
    frames = {}
    observation = {"pose": "synthetic reset"}
    for phase, step, shape in (
        ("before_q", 0, (94, 150, -10 * sign, 10 * sign)),
        ("after_stroke", 5, (164, 162, -5, 5)),
    ):
        rgb, depth = _frame(*shape)
        if missing_depth and phase == "after_stroke":
            depth.fill(0.)
        prefix = f"{phase}_agentview"
        frames.update({f"{prefix}_{name}": data for name, data in
                       (("rgb", rgb), ("depth_m", depth), ("intrinsics", calibration), ("pose", pose))})
        if phase == "before_q":
            frames.update(reset_rgb=rgb, reset_depth_m=depth)
        timestamp = step / 20
        runtime[phase] = {
            "timestamp_s": timestamp, "robot_state": {"base_frame": "robot0_base"},
            "cameras": {"agentview": {"timestamp_s": timestamp, "intrinsics": calibration.tolist()}},
        }
        readout = read_camera(rgb, depth, calibration, pose, frame="robot0_base", timestamp_s=timestamp)
        if phase == "before_q":
            diagnostics["decision"] = {"step": step, "candidate": request.u, "readout": readout}
        else:
            diagnostics["handoff"]["readout"] = readout
    native = evaluate(initial, final, runtime, goal=request.goal)
    full_success = not rejected_program and native["success"]
    constraints = []
    pair = {
        "planned": asdict(request), "case_id": request.slot, "run_id": run_id, "seed": request.seed,
        "q_started": True, "u_started": True, "actual_q": "empty", "actual_u": request.u,
        "failed_phase": "fixture_rejected" if rejected_program else None,
        "failure_reason": "fixture_program_error" if rejected_program else None,
        "constraints": constraints, "environment_closed": True, "tool_calls": 8,
        "host_evaluation": {"initial": initial, "final": final, "endpoint_success": native["success"]},
        "public_entry_frames": "episode/public-entry.npz",
        "public_samples": {"reset": observation, "before_q": observation},
    }
    outcome = {
        "program_ok": not rejected_program, "task_success": full_success, "steps_executed": native["steps"],
        "simulator_duration_s": native["steps"] / 20,
        "termination_reason": "task_succeeded" if full_success else "program_error", "finalization_errors": [],
    }
    receipt = {**assignment, **outcome, "case_id": request.slot, "status": "completed", "worker_module": alignment_study.WORKER,
               "run_id": run_id, "run_dir": str(relative), "wall_s": 1.0}
    receipt.update({key: pair[key] for key in ("q_started", "u_started", "actual_q", "actual_u", "constraints",
                    "failed_phase", "failure_reason", "environment_closed", "tool_calls")})
    np.savez_compressed(run / "episode/public-entry.npz", **frames)
    (run / "episode/steps.jsonl").write_text("".join(json.dumps({
        "step_index": step, "simulator_time_s": step / 20, "action": [request.u, step], "ok": True,
    }) + "\n" for step in range(1, native["steps"] + 1)))
    for path, data in {
        case / "request.json": assignment, case / "receipt.json": receipt,
        run / "run.json": {"run_id": run_id, "seed": request.seed, "status": "finalized"},
        run / "outcome.json": outcome, run / "pair.json": pair,
        run / "episode/reset.json": {"observation": observation}, run / "source/program-result.json": {"result": runtime},
    }.items():
        atomic_json(path, data)
    return case


def _cli(root, *args, module="geoevo.alignment_study"):
    prefix = (str(root),) if module == "geoevo.frozen_run" else ("--archive", str(root))
    return subprocess.run(
        [sys.executable, "-m", module, *prefix, *args], cwd=REPO, check=False, text=True, capture_output=True,
    )


def test_normal_entry_fixture_native_pairing_failure_and_frozen_recovery(tmp_path):
    root = tmp_path / "fixture"
    setup = _cli(root, "prepare", "--config", "configs/geoevo/alignment-p0.json", "--fixture")
    assert setup.returncode == 0, setup.stderr
    assert json.loads(setup.stdout)["evidence_class"] == "synthetic"
    stage = "p0-development"
    assignments = read(root / stage / "schedule.json")
    for row in assignments:
        _case(root, stage, row, missing_depth=row["u"] == "right", rejected_program=row["u"] == "segmented")
    rows = alignment_study.records(root, stage)
    assert len({row["run_id"] for row in rows}) == 8
    assert sum(row["verified"] and row["success"] for row in rows) == 6
    assert sum(row["effect"]["status"] == "missing_read" for row in rows) == 2
    assert sum(row["failure_reason"] == "fixture_program_error" for row in rows) == 2

    report = _cli(root, "report", stage)
    assert report.returncode == 0, report.stderr
    atomic_json(root / stage / "report.json", json.loads(report.stdout))
    decision = _cli(root, "freeze", stage)
    assert decision.returncode == 0, decision.stderr
    assert json.loads(decision.stdout)["candidate_pairs"] == [["center", "left"]]
    assert json.loads(decision.stdout)["ready"] is True
    frozen = _cli(root, module="geoevo.frozen_run")
    assert frozen.returncode == 0, frozen.stderr
    assert json.loads(frozen.stdout)["stages"][stage]["successes"] == 6

    prohibited = _cli(root, "run", stage)
    assert prohibited.returncode != 0
    assert "zero physical launch authority" in prohibited.stderr
    assert read(root / "budget.json")["new_usage"]["physical_launches"] == 0
    stale = root / stage / assignments[0]["slot"] / "receipt.json"
    stale.unlink()
    report = _cli(root, "report", stage)
    assert report.returncode == 0, report.stderr
    assert json.loads(report.stdout)["states"]["awaiting_native_receipt"] == 1


def test_registered_p1_denominator_and_layout_partition():
    config = read(REPO / "configs/geoevo/alignment-p1.json")
    assert len(alignment_schedule.layout_rows(config)) == 51
    assert sum(alignment_schedule.allocations(config).values()) == 282
    config["version"] = "fixture"
    selected = {"context": "positive", "actions": ["center", "right"]}
    pair = alignment_schedule.p1_requests(config, "B1", "ENT-round-4", selected)
    assert len(pair) == 2 and pair[0].seed == pair[1].seed
    assert pair[0].sampling["pair_id"] == pair[1].sampling["pair_id"]
    assert {row.u for row in pair} == set(selected["actions"])
    config["layouts"]["B2"]["target"][0][0] = pair[0].seed
    with pytest.raises(ValueError, match="reused"):
        alignment_schedule.layout_rows(config)


def test_p1_driver_freezes_and_routes_evidence_replacement(tmp_path, monkeypatch):
    from test_alignment_learning import effect, panel

    from geoevo import alignment_report
    from geoevo.alignment_learning import FrozenSelector

    root = tmp_path
    block = "B1"
    config = read(REPO / "configs/geoevo/alignment-p1.json")
    config["version"] = "synthetic"
    config["readout"] = {"position_margin_m": 0.002, "yaw_margin_rad": 0.01}
    config["physical_allocation"] = alignment_schedule.allocations(config)
    atomic_json(root / "registration.json", config)
    atomic_json(root / "p0-development-prior.json", [asdict(row) for row in panel("fixture-p0")])

    recorded = {}

    def add(stage, requests):
        rows = []
        for request in requests:
            sample = effect(request.condition, request.u, f"{request.condition}:{request.seed}",
                            pair_id=request.sampling["pair_id"])
            measured = {
                "position_error_m": sample.position_error_m,
                "yaw_error_rad": sample.yaw_error_rad,
                "stable": sample.stable, "clear": sample.clear, "connected": sample.connected,
            }
            rows.append({
                "assignment": asdict(request), "verified": True, "state": "verified",
                "effect": {**asdict(sample), "actual_action": request.u}, "native_effect": measured,
            })
        recorded[f"{block}-{stage}"] = rows

    monkeypatch.setattr(alignment_report, "records", lambda _root, name: recorded.get(name, []))
    monkeypatch.setattr(alignment_report, "_same_entry", lambda *_args, **_kwargs: True)
    add("initialize", alignment_schedule.p1_requests(config, block, "initialize"))
    for number in range(1, 5):
        for arm in alignment_schedule.ARMS:
            stage = f"{arm}-round-{number}"
            choice = alignment_report.p1_selected(root, config, block, stage)
            assert len(choice["ranking"]) == 12
            add(stage, alignment_schedule.p1_requests(config, block, stage, choice))
            atomic_json(root / f"{block}-{stage}" / "selection.json", choice)
    add("selection", alignment_schedule.p1_requests(config, block, "selection"))
    add("confirmation", alignment_schedule.p1_requests(config, block, "confirmation"))
    atomic_json(root / f"{block}-selection" / "report.json", {"states": {"verified": 8}})
    frozen = alignment_report.freeze(root, block)
    assert set(frozen) == set(alignment_schedule.ARMS)
    for arm, summary in frozen.items():
        selector = FrozenSelector.from_dict(read(Path(summary["selector"])))
        confirmation = alignment_report._validated(recorded[f"{block}-confirmation"])
        assert selector.confirm(confirmation)["eligible"], arm
        assert len(selector.learning) == 12
        assert Path(summary["selector"]).with_name("program.py").is_file()

    target = alignment_schedule.p1_requests(config, block, "target")
    atomic_json(root / f"{block}-target" / "schedule.json", list(map(asdict, target)))
    monkeypatch.setattr(alignment_report, "_public_commitment",
                        lambda _root, _block, row: "center" if row["sampling"]["arm"] == "DEC" else "left")
    selected = alignment_report.p1_selected(root, config, block, "replacement")
    assert len(selected["cells"]) == 2
    replacement = alignment_schedule.p1_requests(config, block, "replacement", selected)
    assert all(alignment_study._program_path(root, row).is_file() for row in replacement)
    assert {row.seed for row in replacement} == {config["layouts"][block]["target"][0][0]}


def test_p0_target_crossing_and_control_coverage_are_separate(monkeypatch):
    from geoevo import alignment_report

    config = read(REPO / "configs/geoevo/alignment-p0.json")
    config["version"] = "synthetic"
    config["readout"] = {"position_margin_m": .007, "yaw_margin_rad": .065}
    cases = []
    monkeypatch.setattr(alignment_report, "_same_entry", lambda *_args, **_kwargs: True)
    for request in alignment_schedule.p0_requests(config, "p0-target"):
        is_position = request.goal == "alignment_position"
        winner = "center" if is_position else "left"
        control = request.u == "C"
        complete = request.u == winner or (control and not is_position)
        cases.append({
            "assignment": asdict(request), "verified": True, "success": complete,
            "effect": {"actual_action": request.u}, "actual_first_contact": {"step": 4},
            "native_handoff": {"within_tolerance": complete, "connected": True},
            "physical_violations": [],
            "public_information": {
                "timely": True, "entry_readout": {"context": request.condition},
                "measurement_error": {"position_m": .002, "yaw_rad": .013},
            },
        })

    panel = alignment_report._target_tradeoff(config, cases, ["center/left"])
    assert len(panel["crossing_pairs"]) == 1
    assert panel["C_gap"] == [{"pair": "center/left", "goal": "alignment_position"}]
    for row in cases:
        if row["assignment"]["u"] == "C":
            row["success"] = True
    panel = alignment_report._target_tradeoff(config, cases, ["center/left"])
    assert len(panel["crossing_pairs"]) == 1
    assert panel["C_successes"] == 4
    assert not panel["C_gap"]
    for row in cases:
        row["success"] = row["assignment"]["u"] == "C"
    panel = alignment_report._target_tradeoff(config, cases, [])
    assert all(actions == ["C"] for actions in panel["solvable_references"].values())
