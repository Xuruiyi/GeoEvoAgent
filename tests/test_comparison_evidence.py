"""Check that incomplete evidence cannot shrink a registered comparison."""

from dataclasses import asdict

import pytest

from cap_harness.artifacts import atomic_json
from geoevo import comparison_evidence
from geoevo.comparison_evidence import compare_registered
from geoevo.experiments import ExperimentRequest
from geoevo.open_compare import _scheduled_rows


def _record(run_id, *, success=True, steps=10, constraint=False, state="verified"):
    return {
        "verified": state == "verified", "run_id": run_id, "success": success, "state": state,
        "condition": "condition", "constraint": constraint, "steps": steps,
    }


def test_shared_and_missing_slots_preserve_full_denominator():
    roles = {
        "reselect": {1: _record("run-1"), 2: _record("run-2")},
        "keep": {1: _record("run-3", success=False, steps=19),
                 2: _record("run-4", success=False, steps=33, constraint=True, state="terminal_failure")},
        "empty": {1: _record("run-1"), 2: _record("run-2")},
    }
    result = compare_registered([1, 2, 3], roles, check_pair=lambda *_: {"matched": True})
    assert result["roles"]["keep"]["expected"] == 3
    assert result["roles"]["keep"]["failed_cost"]["steps"] == 52
    assert result["roles"]["keep"]["constraint_slots"] == 1
    assert result["comparisons"]["reselect_vs_empty"]["shared_run"] == 2
    assert result["comparisons"]["reselect_vs_empty"]["missing"] == 1
    assert result["comparisons"]["reselect_vs_keep"]["clean_step_pairs"] == 0
    assert result["unique_runs"] == 3


def test_reject_reused_run_across_slots_and_wrong_context():
    first = _record("run-1")
    second = _record("run-1")
    with pytest.raises(ValueError, match="crosses assignments"):
        compare_registered([1, 2], {"first": {1: first}, "second": {2: second}})
    with pytest.raises(ValueError, match="outside"):
        compare_registered([1], {"first": {2: first}})
    with pytest.raises(ValueError, match="duplicated"):
        compare_registered([1, 1], {"first": {1: first}})
    with pytest.raises(ValueError, match="crosses assignments"):
        compare_registered([1], {"first": {1: first}, "second": {1: {**second, "actual_q": "different"}}})


def test_wrong_native_match_has_no_observed_pair_delta():
    result = compare_registered(
        [1], {"first": {1: _record("run-1")}, "second": {1: _record("run-2")}},
        check_pair=lambda *_: {"matched": False, "reason": "different registered reset"},
    )
    comparison = result["comparisons"]["first_vs_second"]
    assert comparison["expected"] == 1
    assert comparison["observed"] == 0
    assert comparison["unmatched"] == 1
    assert comparison["pairs"][0]["whole_request_steps_saved"] is None


def test_schedule_truncation_cannot_reduce_registered_count(tmp_path):
    schedule = tmp_path / "schedule.json"
    schedule.write_text('[{"slot": "one"}]')
    with pytest.raises(ValueError, match="frozen denominator"):
        _scheduled_rows(tmp_path, {"rows": [], "denominator": 2})


def test_endpoint_rejects_different_frozen_program_and_actual_route(tmp_path, monkeypatch):
    assignment = asdict(ExperimentRequest("case"))
    case = tmp_path / "case"
    run = case / "0001" / "run-fixture"
    atomic_json(case / "request.json", assignment)
    row = {
        **assignment, "run_id": run.name, "run_dir": "case/0001/run-fixture",
        "q_started": True, "u_started": True, "actual_q": "other", "actual_u": "full",
    }
    atomic_json(case / "receipt.json", row)
    atomic_json(run / "pair.json", {})
    atomic_json(run / "run.json", {"status": "finalized"})
    atomic_json(run / "source/program-result.json", {
        "result": {"q_started": True, "u_started": True, "selected_q": "other", "selected_u": "full"},
    })
    (case / "program.py").write_text("actual program")
    frozen = tmp_path / "program.py"
    frozen.write_text("registered program")
    monkeypatch.setattr(comparison_evidence, "verified_rollout", lambda *_: True)
    with pytest.raises(ValueError, match="differs from frozen source"):
        comparison_evidence.endpoint(case / "receipt.json", assignment=assignment, program=frozen)
    frozen.write_text("actual program")
    with pytest.raises(ValueError, match="Q differs from frozen route"):
        comparison_evidence.endpoint(
            case / "receipt.json", assignment=assignment, program=frozen,
            route={"q": "empty", "low": "full", "high": None, "threshold": None},
        )
