import json
from pathlib import Path

import pytest

from cap_harness.artifacts import atomic_json
from geoevo import open_budget, open_pilot


def test_closed_project_balance_accepts_both_formats_and_rejects_outstanding_work():
    inherited = {"physical_launches": 3658, "experiment_actor_entries": 440}
    current = {"status": "closed", "unresolved": 0, "project_remaining": inherited,
               "outstanding_reservation": 0}
    previous = {"status": "closed", "unresolved": 0, "closed_balance": inherited,
                "inflight": 0, "facility_recovery_pending": 0}
    assert open_budget.closed_project_balance(current) == open_budget.closed_project_balance(previous) == inherited
    for key in ("inflight", "unresolved", "outstanding_reservation", "facility_recovery_pending"):
        with pytest.raises(ValueError, match="no outstanding"):
            open_budget.closed_project_balance({**current, key: 1})
    with pytest.raises(ValueError, match="no outstanding"):
        open_budget.closed_project_balance({**current, "status": "active"})


def pilot(tmp_path):
    atomic_json(tmp_path / open_budget.CONFIG, {
        "physical_allocation": {"development": 2, "confirmation": 3},
        "limits": {"physical_launches": 5},
        "project_remaining_at_start": {"physical_launches": 12},
        "formal_excluded_seeds": [9],
    })
    return tmp_path


def test_admission_and_partial_native_receipt(tmp_path):
    root = pilot(tmp_path)
    first, second = root / "first", root / "second"
    open_budget.admit(root, "development", [first, second])
    with pytest.raises(ValueError, match="allocation exceeded"):
        open_budget.admit(root, "development", [root / "retry"])
    with pytest.raises(ValueError, match="Reconcile"):
        open_budget.admit(root, "development", [first])
    run = first / "0001/run-test"
    atomic_json(first / "request.json", {"seed": 1})
    atomic_json(run / "run.json", {"status": "in_progress"})
    atomic_json(run / "episode/reset.json", {})
    (run / "episode/steps.jsonl").write_text('{"step_index":3,"simulator_time_s":0.15}\n{"step_index":')
    report = open_budget.inspect(root)
    assert report["states"] == {"launched_no_terminal": 1, "reserved_without_proof": 1}
    assert report["observed_cost"]["steps_executed"] == 3
    assert report["physical_launches"] == 1
    assert report["launch_exposure_upper_bound"] == 2
    assert report["unresolved_attempts"] == 2
    assert json.loads((run / "run.json").read_text())["status"] == "in_progress"

    atomic_json(first / "receipt.json", {"run_id": run.name, "steps_executed": 3})
    atomic_json(second / "receipt.json", {"run_id": None, "status": "worker_error"})
    report = open_budget.inspect(root)
    assert report["physical_launches"] == 2
    assert report["unresolved_attempts"] == 0
    assert report["project_physical_remaining_uncommitted"] == 10


def test_only_reconciled_unsubmitted_attempt_can_release(tmp_path, monkeypatch):
    root = pilot(tmp_path)
    case = root / "unsubmitted"
    open_budget.admit(root, "development", [case])
    with pytest.raises(ValueError, match="live launcher"):
        open_budget.release_unsubmitted(root, case)
    monkeypatch.setattr(open_budget, "_start_time", lambda pid: None)
    open_budget.release_unsubmitted(root, case)
    assert open_budget.inspect(root)["launch_exposure_upper_bound"] == 0
    open_budget.admit(root, "development", [case])
    assert len(open_budget._entries(root)["unsubmitted"]["unsubmitted_dispatches"]) == 1


def test_budget_rejects_evidence_of_formal_overlap(tmp_path):
    root = pilot(tmp_path)
    case = root / "wrong"
    open_budget.admit(root, "development", [case])
    atomic_json(case / "request.json", {"seed": 9})
    with pytest.raises(ValueError, match="formal holdout seed"):
        open_budget.inspect(root)


def test_shared_admission_respects_closed_budget(tmp_path):
    root = pilot(tmp_path)
    atomic_json(root / "budget.json", {"status": "active"})
    open_budget.admit(root, "development", [root / "first"])
    atomic_json(root / "budget.json", {"status": "closed"})
    with pytest.raises(ValueError, match="settled"):
        open_budget.admit(root, "development", [root / "unused"])
    assert set(open_budget._entries(root)) == {"first"}


def test_latest_closed_balance_is_supported_and_limits_cannot_exceed_it(tmp_path):
    config = json.loads(Path(open_budget.DEFAULT_CONFIG).read_text())
    balance = {"physical_launches": 600, "experiment_actor_entries": 50,
               "input": 2_000_000, "output": 400_000}
    parent_checkpoint = tmp_path / "previous-checkpoint.json"
    parent_budget = tmp_path / "previous-budget.json"
    for path in (parent_checkpoint, parent_budget):
        atomic_json(path, {"project_remaining": balance})
    config.update(parent_checkpoint=str(parent_checkpoint), parent_budget=str(parent_budget),
                  project_remaining_at_start=balance)
    path = tmp_path / "pilot.json"
    atomic_json(path, config)
    root = tmp_path / "pilot"
    open_budget.initialize(root, path)
    with pytest.raises(ValueError, match="formal holdout seed"):
        open_budget.check_seeds(root, (801,))
    config["limits"]["experiment_actor_entries"] = 51
    atomic_json(path, config)
    with pytest.raises(ValueError, match="inherited project balance"):
        open_budget.initialize(tmp_path / "over-cap", path)


def test_development_uses_default_workers_and_accepts_registered_maximum(tmp_path, monkeypatch):
    open_budget.initialize(tmp_path)
    config_path = tmp_path / "development.json"
    allocations = []

    def register(config, stage, directory):
        allocations.append(config["limits"]["workers"])
        return []

    monkeypatch.setattr(open_pilot.m3_supplement, "register", register)
    config = {"stages": {"development": {}}, "limits": {}}
    for limits in ({}, {"workers": 24}):
        config["limits"] = limits
        atomic_json(config_path, config)
        open_pilot.develop(tmp_path, config_path, "development", run=False)
    assert allocations == [18, 24]
    config["limits"]["workers"] = 25
    atomic_json(config_path, config)
    with pytest.raises(ValueError, match="registered simulation concurrency limit"):
        open_pilot.develop(tmp_path, config_path, "development", run=False)
