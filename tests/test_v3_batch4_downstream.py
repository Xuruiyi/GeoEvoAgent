from pathlib import Path

import pytest

from geoevo import d0_study, first_program_worker, v3_batch4_downstream
from geoevo.m3_supplement import read


def test_formal_blueprint_tracks_distinct_blocks_and_rejects_missing_p1(tmp_path):
    archive = tmp_path / "p1"
    config = d0_study.formal_config(archive, tmp_path / "parent.json", {})
    assert len(config["blocks"]) == 6
    targets = [
        row["seed"] for block in config["blocks"].values()
        for panel in block.values() for row in panel["targets"]
    ]
    assert len(targets) == len(set(targets)) == 48
    with pytest.raises(ValueError, match="closed, admitted native P1"):
        d0_study.prepare(tmp_path / "d0", config)
    assert not (tmp_path / "d0/registration.json").exists()


def test_d1_keeps_reference_layouts_and_four_contexts_independent(tmp_path):
    spec = v3_batch4_downstream.d1_spec(tmp_path, Path("outputs/v3-batch3/physical-settlement.json"))
    review = first_program_worker.preflight(spec)
    assert not review["eligible"]
    assert len(review["requests"]) == 8
    assert all(not row["parent_has_complete_route"] for row in review["requests"].values())
    assert set(spec["contexts"]) == set(first_program_worker.CONTEXT_ROLES)
    assert {row["seed"] for row in spec["requests"]}.isdisjoint(
        row["seed"] for row in spec["reference_plan"]["requests"]
    )
    assert all(read(tmp_path / "reference-compilation" / action / "compilation.json")["status"] == "compiled"
               for action in ("A", "B", "C"))


def test_d1_reference_plans_use_admitted_frozen_control(tmp_path):
    origin = Path("outputs/v3-batch7/rebound-face2").resolve()
    parent = origin / "budget.json"
    control = read(origin / "registration.json")["control"]
    options = {"control": control, "batch5": True, "independent_layouts": ((66501, 66502), (66611, 66612)),
               "side_view": True, "reference_origin": origin}
    first = tmp_path / "first"
    v3_batch4_downstream.d1_spec(first, parent, **options)
    assert (first / "reference-programs/C.py").read_bytes() == (origin / "programs/C.py").read_bytes()


def test_d0_aspire_uses_original_pending_submission_and_preserves_failed_candidate(monkeypatch, tmp_path):
    calls = []
    journal = {}

    def register(root, slot, prompt, **binding):
        assert '"candidate":' in prompt and '"parent_program": "parent"' in prompt
        journal.setdefault(slot, {"slot": slot, "state": "ready", **binding})
        return root / "actors" / slot

    def reconcile(root, slot):
        calls.append(("lookup", slot))
        journal[slot].update(state="completed", receipt={"dispatch": "original-submission", "billable_upper": None})

    def dispatch(root, *, workers, blocks):
        assert workers == 1 and blocks == ["same-data-b1"]
        for slot, row in journal.items():
            if row["state"] == "ready":
                calls.append(("submit", slot))
                row.update(state="failed", receipt={"dispatch": "new-failed-submission", "billable_upper": None})

    actor = d0_study.open_actor
    monkeypatch.setattr(actor, "register", register)
    monkeypatch.setattr(actor, "reconcile", reconcile)
    monkeypatch.setattr(actor, "dispatch_ready", dispatch)
    monkeypatch.setattr(actor, "status", lambda root: {"slots": list(journal.values())})
    monkeypatch.setattr(actor, "source", lambda path: "result = {}" if path.name.endswith("p1") else None)
    first, second = "same-data-b1-p1", "same-data-b1-p2"
    journal[first] = {"slot": first, "state": "submitted"}
    candidates = d0_study.BoundedAspire(tmp_path, "same-data", "b1").propose(public={}, parent="parent", count=2)
    assert calls == [("lookup", first), ("submit", second)]
    assert [row["origin"] for row in candidates] == ["original-submission", "new-failed-submission"]
    assert [row["source"] for row in candidates] == ["result = {}", None]
