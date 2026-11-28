"""Keep registered dispositions and charge one native run across roles."""

import pytest

from geoevo.v3_batch3_report import _settle_runs, _trace


def test_stage_views_share_cost_but_keep_each_assignment(tmp_path):
    run = "run-1"
    endpoint = {
        "run_id": run, "receipt": str(tmp_path / "case" / "receipt.json"), "run": str(tmp_path / run),
        "verified": True, "success": False, "constraint": False, "state": "verified", "steps": 12,
        "task_version": "task-v1", "scoring_version": "host-v1", "slot": "case",
    }
    known = _trace(endpoint, stage="source", evidence_class="synthetic")
    alias = _trace(endpoint, stage="regression", evidence_class="synthetic")
    missing = _trace({"slot": "unsubmitted", "state": "not_started"}, stage="target", evidence_class="synthetic")
    pending = _trace({"slot": "pending", "state": "reserved_without_proof"}, stage="target",
                     evidence_class="synthetic")
    assert [row["state"] for row in (known, alias, missing, pending)] == [
        "valid_failure", "valid_failure", "not_started", "unresolved",
    ]
    report = _settle_runs([known, alias, missing, pending])
    cost = report["cost_by_evidence_class"]["synthetic"]
    assert cost["run_count"] == 1
    assert cost["total_known_cost"]["steps"] == 12
    assert cost["missing_cost_fields"]["wall_s"] == 1
    assert report["by_native_run"][run]["stages"] == ["source", "regression"]
    assert report["by_request_id"]["unsubmitted"] == [2]
    with pytest.raises(ValueError, match="inconsistent steps"):
        _settle_runs([known, {**alias, "cost": {**alias["cost"], "steps": 13}}])
