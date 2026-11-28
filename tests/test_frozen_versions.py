"""Acceptance cases for exact-scope append selection and original regression cells."""

from __future__ import annotations

import pytest

from geoevo import frozen_capability as consumer
from geoevo import frozen_versions as versions
from geoevo.retainer_directional import public_workorder
from geoevo.retainer_directional_policy import LEFT, RIGHT, VERSION
from geoevo.retainer_directional_study import FIXTURE_WORKER


def _grid():
    return {
        key: {
            "verified": True, "success": True, "constraint": False,
            "run_id": key, "receipt": f"{key}/receipt.json",
            "route": {"q": "empty", "u_low": "feedback"}, "scoring_version": "retainer-host-v4",
        }
        for key in ("old-retained", "old-returning")
    }


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"success": False}, "lost_compliant_cell"),
        ({"constraint": True}, "new_process_violation"),
        ({"verified": False}, "unresolved_regression"),
        ({"run_id": "different-run"}, "old_binding_changed"),
    ],
)
def test_one_fixed_regression_grid_accepts_and_rejects_as_registered(change, reason):
    grid = _grid()
    source = [grid["old-retained"]]
    assert versions.evaluate_append(list(grid), grid, grid, source)["accepted"]
    candidate = {**grid, "old-retained": {**grid["old-retained"], **change}}
    verdict = versions.evaluate_append(list(grid), grid, candidate, source)
    assert verdict["registered_old_cells"] == len(grid)
    assert not verdict["accepted"]
    assert reason in verdict["reasons"]
    assert verdict["old_regression"][1]["reasons"] == []


def test_missing_candidate_or_source_evidence_keeps_the_parent():
    grid = _grid()
    verdict = versions.evaluate_append(list(grid), grid, {"old-retained": grid["old-retained"]}, [])
    assert verdict["reasons"] == ["unresolved_regression", "independent_source_unqualified"]
    assert verdict["old_regression"][1]["candidate"] is None


def test_public_consumer_appends_only_the_decided_domain(tmp_path):
    parent = versions._legacy_capability()
    candidate = versions._candidate(parent, public_workorder(RIGHT), FIXTURE_WORKER)
    meta = {
        "kind": versions.KIND, "evidence_class": "synthetic", "physical_authority": 0,
        "parent": versions._serialized(parent), "candidate": versions._serialized(candidate),
    }
    approved, rejected = tmp_path / "approved", tmp_path / "rejected"
    versions._write_decision(approved, meta, {"accepted": True, "reasons": []})
    versions._write_decision(rejected, meta, {"accepted": False, "reasons": ["lost_compliant_cell"]})
    for version_root in (approved, rejected):
        assert consumer.lookup(parent.task, parent.goal, parent.api, version_root=version_root) == parent
    assert consumer.lookup(candidate.task, RIGHT, VERSION, version_root=approved) == candidate
    for scope, version_root in ((RIGHT, rejected), (LEFT, approved)):
        with pytest.raises(consumer.CapabilityError, match="incompatible goal"):
            consumer.lookup(candidate.task, scope, VERSION, version_root=version_root)
    with pytest.raises(consumer.CapabilityError, match="parent belongs to a different public scope"):
        consumer.lookup(candidate.task, RIGHT, VERSION, version_root=approved, fallback_parent=True)
    with pytest.raises(ValueError, match="Registered content changed"):
        versions._write_decision(rejected, meta, {"accepted": True, "reasons": []})


def test_second_increment_preserves_first_scope_even_when_declined(tmp_path):
    legacy = versions._legacy_capability()
    first = versions._candidate(legacy, public_workorder(RIGHT), FIXTURE_WORKER)
    second = versions._candidate(first, public_workorder(LEFT), FIXTURE_WORKER)
    start, accepted, rejected = (tmp_path / phase for phase in ("start", "accepted", "rejected"))
    base = {"evidence_class": "synthetic", "physical_authority": 0}
    versions._write_decision(start, {
        **base, "kind": versions.KIND,
        "parent": versions._serialized(legacy), "candidate": versions._serialized(first),
    }, {"accepted": True, "reasons": []})
    incremental = {
        **base, "kind": versions.CHAIN_KIND, "previous_version_root": str(start),
        "parent": versions._serialized(first), "candidate": versions._serialized(second),
    }
    versions._write_decision(accepted, incremental, {"accepted": True, "reasons": []})
    versions._write_decision(rejected, incremental, {"accepted": False, "reasons": ["unresolved_regression"]})
    for root in (accepted, rejected):
        assert consumer.lookup(legacy.task, legacy.goal, legacy.api, version_root=root) == legacy
        assert consumer.lookup(legacy.task, RIGHT, VERSION, version_root=root) == first
    assert consumer.lookup(legacy.task, LEFT, VERSION, version_root=accepted) == second
    with pytest.raises(consumer.CapabilityError, match="incompatible goal"):
        consumer.lookup(legacy.task, LEFT, VERSION, version_root=rejected)
