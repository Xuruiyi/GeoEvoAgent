from dataclasses import asdict
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo import frozen_capability, open_budget, retainer_delivery


def test_settlement_charges_interrupted_attempt_without_expanding_denominator(tmp_path, monkeypatch):
    root = tmp_path / "delivery"
    root.mkdir()
    start = {"physical_launches": 10, "experiment_actor_entries": 2, "input": 100, "output": 100}
    parent = tmp_path / "parent.json"
    atomic_json(parent, {"status": "closed", "project_remaining": start})
    atomic_json(root / open_budget.CONFIG, {
        "id": "settlement-test", "parent_budget": str(parent), "project_remaining_at_start": start,
        "limits": {"physical_launches": 3, "experiment_actor_entries": 0, "input": 0, "output": 0},
        "physical_allocation": {"registered": 1, "recovery": 1, "unused": 1},
        "formal_excluded_seeds": [],
    })
    capability = frozen_capability.Capability(
        task="retainer", goal="fixture-goal", api="fixture-api", version="fixture-version",
        successor="fixture-successor", language="fixture goal", required_tools=("get_observation",),
        worker="fixture-worker", scoring="fixture-score", parent=None, selection="fixture",
    )
    atomic_json(root / retainer_delivery.REGISTRATION, {"denominator": 1, "requests": {"sample": {
        "capability": asdict(capability), "scoring": capability.scoring,
        "assignment": {"seed": 11, "condition": "returning"}, "program": "program.py",
        "selection": "decision.json",
    }}})
    original, recovery = "physical/sample", "physical/recovery-001/sample"
    open_budget.admit(root, "registered", [root / original])
    open_budget.admit(root, "recovery", [root / recovery])
    old_run, new_run = f"{original}/0011/run-old", f"{recovery}/0011/run-new"
    for run in (old_run, new_run):
        (root / run / "episode").mkdir(parents=True)
        atomic_json(root / run / "episode/reset.json", {})
    (root / old_run / "episode/steps.jsonl").write_text(
        '{"step_index":3,"simulator_time_s":0.15}\n', encoding="utf-8",
    )
    receipt_path = f"{recovery}/receipt.json"
    receipt = {"run_id": "run-new", "task_success": False, "constraints": [], "steps_executed": 4,
               "simulator_duration_s": 0.2, "tool_calls": 2, "wall_s": 0.7}
    atomic_json(root / receipt_path, receipt)

    def read_result(loaded, output_root, *, request_id):
        assert (loaded, output_root, request_id) == (capability, root, "sample")
        return {
            "state": "completed", "request_id": request_id, "capability_version": capability.version,
            "scoring_version": capability.scoring, "request": str(root / recovery / "request.json"),
            "native_run": str(root / new_run), "receipt_path": str(root / receipt_path), "receipt": receipt,
            "host_score": {"endpoint_success": False}, "attempts": [
                {"case": original, "run": old_run, "receipt": None, "facility": {"run_id": "run-old"}},
                {"case": recovery, "run": new_run, "receipt": receipt_path},
            ],
        }

    monkeypatch.setattr(frozen_capability, "lookup", lambda *args, **kwargs: capability)
    monkeypatch.setattr(frozen_capability, "load", lambda value: value)
    monkeypatch.setattr(frozen_capability, "read_result", read_result)
    monkeypatch.setattr(retainer_delivery, "_rehearsal", lambda *args: {"real_usage": {"physical_launches": 0}})

    ledger = retainer_delivery.close(root)
    assert ledger["panels"][retainer_delivery.PANEL] == {"denominator": 1, "states": {"valid_failure": 1}}
    assert ledger["physical_launches"] == ledger["physical_native_resets"] == 2
    assert ledger["cost"] == {"steps_executed": 7, "simulator_duration_s": 0.35, "tool_calls": 2, "wall_s": 0.7}
    assert ledger["allocations"]["recovery"]["launched"] == ledger["closed_unused_slots"] == 1
    assert ledger["unresolved_attempts"] == 0
    assert ledger["project_remaining"] == {**start, "physical_launches": 8}
    monkeypatch.chdir(tmp_path)
    assert retainer_delivery.close(Path("delivery")) == ledger
