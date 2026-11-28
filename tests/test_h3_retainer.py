import ast
from collections import Counter
from dataclasses import asdict
import json

import pytest

from cap_harness.artifacts import atomic_json
from cap_harness.runtime import _ProgramValidator
from geoevo import h3_retainer as panel
from geoevo import h3_retainer_receipts as receipts
from geoevo import m3_supplement, open_budget


@pytest.fixture
def batch(tmp_path):
    config = m3_supplement.read(panel.CONFIG)
    directory = tmp_path / panel.STAGE
    directory.mkdir()
    plan = panel.panel_config(config)
    requests = m3_supplement.planned_requests(
        plan, panel.STAGE, goal="unload_carrier_pick_place", version=config["scenario_version"],
    )
    atomic_json(tmp_path / open_budget.CONFIG, {**config, "formal_excluded_seeds": [39999]})
    atomic_json(directory / "schedule.json", [asdict(request) for request in requests])
    sources = directory / "frozen-source"
    sources.mkdir()
    for path in plan["stages"][panel.STAGE]["paths"]:
        (sources / f"{path['id']}.py").write_text(panel.source_for(*path["args"]))
    return tmp_path, plan, requests


def _record(root, request, directory, *, limited=False, facility=False, missing_outer=False):
    source = (root / panel.STAGE / f"frozen-source/{request.u}.py").read_text()
    case = directory / request.slot
    case.mkdir()
    (case / "program.py").write_text(source)
    atomic_json(case / "request.json", asdict(request))
    prefix = directory.name
    run = case / str(request.seed) / f"run-{prefix}-{request.slot}"
    atomic_json(run / "run.json", {"run_id": run.name, "seed": request.seed, "status": "finalized"})
    atomic_json(run / "episode/reset.json", {})
    steps = 1100 if limited else 12
    (run / "episode/steps.jsonl").write_text(
        json.dumps({"step_index": steps, "simulator_time_s": steps / 20}) + "\n",
    )
    terminal = {
        "program_ok": not facility, "task_success": not limited and not facility,
        "steps_executed": steps, "simulator_duration_s": steps / 20, "finalization_errors": [],
        "termination_reason": "harness_error" if facility else ("step_limit" if limited else "task_succeeded"),
        "timing": {"wall_s": 1.5},
    }
    atomic_json(run / "outcome.json", terminal)
    diagnostics = {
        "failure_reason": terminal["termination_reason"] if limited or facility else None,
        "failed_phase": None, "q_started": True, "u_started": True, "actual_q": request.q,
        "actual_u": request.u.rsplit("-", 1)[1], "response": 0.0, "constraints": ["step_limit"] if limited else [],
        "program_constraints": [], "environment_closed": not facility, "tool_calls": 12,
    }
    if not facility:
        (run / "source").mkdir()
        (run / "source/program.py").write_text(source)
        atomic_json(run / "pair.json", {
            **diagnostics, "run_id": run.name, "seed": request.seed, "case_id": request.slot,
            "planned": asdict(request), "q_response": {"valid": True}, "sampling": request.sampling,
            "host_evaluation": {"endpoint_success": terminal["task_success"]},
            "public_policy_diagnostics": {}, "public_samples": {},
        })
    if not missing_outer:
        atomic_json(case / "receipt.json", {
            **asdict(request), **terminal, **diagnostics, "case_id": request.slot, "run_id": run.name,
            "run_dir": str(run.relative_to(directory)), "status": "worker_error" if facility else "completed",
            "q_response_valid": True, "wall_s": 2.0,
        })
    return case


def test_fixed_groups_and_common_compiled_shell(batch):
    _, _, requests = batch
    profiles = {(request.q, request.u.rsplit("-", 1)[1]) for request in requests}
    assert profiles == {(q, u) for q in ("empty", "short_release") for u in ("indexed", "feedback")}
    assert len(requests) == len({request.slot for request in requests}) == 64
    assert set(Counter((request.seed, request.condition) for request in requests).values()) == {4}
    assert {(r.max_steps, r.timeout_s, r.invalid_sensor) for r in requests} == {(1100, 210, False)}
    for start in range(0, 64, 8):
        wave = requests[start:start + 8]
        assert Counter(r.condition for r in wave) == {"retained": 4, "returning": 4}
        assert len({r.seed for r in wave}) == 2
        assert set(Counter(r.u for r in wave).values()) == {2}

    shells = set()
    for q, u in profiles:
        tree = ast.parse(panel.source_for(q, u))
        _ProgramValidator().visit(tree)
        compile(tree, "<policy>", "exec")
        shell = [
            statement for statement in tree.body
            if not (isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in {"q_name", "low_name"}
                for target in statement.targets
            ))
            and not (isinstance(statement, ast.FunctionDef) and statement.name in {"q", "u"})
        ]
        shells.add(ast.dump(ast.Module(body=shell, type_ignores=[])))
    assert len(shells) == 1


def test_prior_seed_exclusion(tmp_path):
    for name in ("configs/geoevo", "outputs", "validation-artifacts", "项目文档"):
        (tmp_path / name).mkdir(parents=True)
    own = tmp_path / "configs/geoevo/h3-retainer.json"
    own.write_text("[38001]")
    root = tmp_path / "outputs/current"
    assert panel.check_prior_seeds(tmp_path, [38001], root, own)["overlaps"] == []
    old = tmp_path / "outputs/old/schedule.json"
    atomic_json(old, [{"seed": 38001}])
    with pytest.raises(ValueError, match=r"outputs/old/schedule\.json"):
        panel.check_prior_seeds(tmp_path, [38001], root, own)


def test_different_choices_and_hard_bounds():
    config = m3_supplement.read(panel.CONFIG)
    config["choices"]["feedback"] = config["choices"]["indexed"]
    with pytest.raises(ValueError, match="distinct"):
        panel.panel_config(config)
    config = m3_supplement.read(panel.CONFIG)
    config["physical_allocation"]["recovery"] = 5
    with pytest.raises(ValueError, match="design"):
        panel.panel_config(config)


def test_waves_balance_and_no_relaunch_of_native_limits(batch, monkeypatch):
    root, config, requests = batch
    monkeypatch.setattr(panel, "_preflight", lambda root: (config, requests))
    calls = []

    def fake_collect(items, directory, workers, worker_module):
        assert open_budget.inspect(root)["launch_exposure_upper_bound"] == len(calls) + len(items)
        assert workers == len(items) == 8
        for request, _ in items:
            _record(root, request, directory, limited=not calls)
            calls.append(request.slot)

    monkeypatch.setattr(panel.experiments, "collect_pairs", fake_collect)
    assert receipts.audit(root)["states"] == {"not_started": 64}
    first = panel.dispatch(root, waves=1)
    assert first["states"] == {"completed": 7, "failed": 1, "not_started": 56}
    assert first["slots"][0]["attempts"][0]["limit_hits"] == ["step_limit"]
    assert first["budget"]["project_physical_remaining_uncommitted"] == 3837
    full = panel.dispatch(root)
    assert full["states"] == {"completed": 63, "failed": 1}
    assert len(calls) == len(set(calls)) == full["physical_launches"] == 64
    assert full["budget"]["physical_remaining_uncommitted"] == 4
    assert full["budget"]["project_physical_remaining_uncommitted"] == 3781
    assert len(list((root / "prelaunch").glob("*.json"))) == 8


def test_reconcile_native_terminal_preserves_slot_and_charge(batch):
    root, _, requests = batch
    request = requests[0]
    directory = root / panel.STAGE
    open_budget.admit(root, "confirmation", [directory / request.slot])
    _record(root, request, directory, missing_outer=True)
    before = receipts.audit(root)
    assert before["states"]["unresolved"] == 1
    assert before["physical_launches"] == 1
    assert receipts.reconcile(root, request.slot)["status"] == "reconciled_native_terminal"
    after = receipts.audit(root)
    assert after["states"]["completed"] == 1
    assert after["physical_launches"] == 1


def test_recovery_requires_independent_evidence_and_preserves_both_attempts(batch, monkeypatch):
    root, config, requests = batch
    directory = root / panel.STAGE
    request, limited = requests[:2]
    open_budget.admit(root, "confirmation", [directory / request.slot, directory / limited.slot])
    case = _record(root, request, directory, facility=True)
    _record(root, limited, directory, limited=True)
    failure = {"status": "facility_failure", "attempt": str(case.relative_to(root)),
               "reason": "facility interruption of synthetic worker"}
    with pytest.raises(ValueError, match="independent facility evidence"):
        receipts.recognize_facility(root, request, failure)
    evidence = root / "host.log"
    evidence.write_text("synthetic beam host failure")
    failure["independent_host_failure"] = evidence.name
    wrong = {**failure, "attempt": str((directory / limited.slot).relative_to(root))}
    with pytest.raises(ValueError, match="Native terminal task"):
        receipts.recognize_facility(root, limited, wrong)

    monkeypatch.setattr(panel, "_preflight", lambda root: (config, requests))
    evidence_path = root / "disposition.json"
    atomic_json(evidence_path, failure)

    def fake_collect(items, directory, workers, worker_module):
        assert items[0][0] == request
        assert workers == 1
        assert (directory / "frozen-source" / f"{request.u}.py").is_file()
        _record(root, request, directory)

    monkeypatch.setattr(panel.experiments, "collect_pairs", fake_collect)
    audit = panel.recover(root, request.slot, evidence_path)
    assert audit["denominator"] == 64
    assert audit["states"]["completed"] == audit["states"]["failed"] == 1
    assert audit["recognized_facility_attempts"] == audit["recoveries_started"] == 1
    assert audit["physical_launches"] == 3
    assert audit["slots"][0]["recovered"]
    assert [a["status"] for a in audit["slots"][0]["attempts"]] == ["facility_failure", "completed"]
    assert audit["slots"][0]["attempts"][0]["cost"]["steps_executed"] == 12
    assert audit["slots"][0]["selected_attempt"].startswith("confirmation/recovery-001/")
    with pytest.raises(ValueError):
        panel.recover(root, request.slot, evidence_path)


def test_recovery_allocation_has_no_fifth_reservation(batch):
    root, _, requests = batch
    recovery = receipts.recovery_directory(root, 1)
    open_budget.admit(root, "recovery", [recovery / req.slot for req in requests[:4]])
    with pytest.raises(ValueError, match="allocation exceeded"):
        open_budget.admit(root, "recovery", [recovery / requests[4].slot])
    audit = open_budget.inspect(root)
    assert audit["physical_launches"] == 0
    assert audit["launch_exposure_upper_bound"] == 4
