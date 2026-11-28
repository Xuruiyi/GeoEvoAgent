from itertools import product
from pathlib import Path

import pytest

from geoevo import (
    first_program_worker,
    frozen_capability,
    frozen_versions,
    native_promotion,
    native_successor,
    v3_batch4_downstream,
)
from geoevo.alignment_study import freeze_json
from geoevo.m3_supplement import read
from geoevo.retainer_directional import CONDITIONS
from geoevo.retainer_directional_policy import (
    BOUNDED_RETAINED_RELEASE,
    DIRECTIONS,
    EGRESS_CONTACT,
    LEFT,
    OPENING_FEEDBACK,
    PAIRED_UNLOAD,
    PUBLIC_FEEDBACK,
    source_for,
)


def test_reference_authorization_and_early_stop_reuse_original_identity(tmp_path, monkeypatch):
    parent = tmp_path / "parent.json"
    freeze_json(parent, {"status": "closed", "unresolved": 0, "outstanding_reservation": 0,
                         "project_remaining": {"physical_launches": 3630}})
    control = {"control_profile": EGRESS_CONTACT, "c_profile": PUBLIC_FEEDBACK}
    root = tmp_path / "first-reference"
    design = native_successor.reference_design(parent, 65501, LEFT, "returning", control, [75001, 75002])
    native_successor.prepare(root, **design)
    assert native_successor.read_frozen(root)["states"]["not_started"] == 3
    with pytest.raises(ValueError, match="Authorize"):
        native_successor.dispatch(root)

    config = read(root / "registration.json")
    approval = {**native_successor._approval(root, config), "approved_by": "fixture",
                "approval_ref": "tests/test_native_successor.py"}
    native_successor.authorize(root, approval)
    calls = []

    def run(request, source, output_dir, *, worker_module):
        assert worker_module == native_successor.WORKER_MODULE
        assert source == (root / "programs/B.py").read_text(encoding="utf-8")
        case = output_dir / request.slot
        native = case / str(request.seed) / "run-fixture"
        native.mkdir(parents=True)
        freeze_json(case / "request.json", request.to_dict())
        freeze_json(case / "receipt.json", {"status": "completed", "run_id": native.name,
                                            "steps_executed": 111, "wall_s": 12.5})
        calls.append(request.slot)

    def rows(root, config, assignments):
        return [{"assignment": row, "state": "verified", "verified": True, "success": True, "constraint": False}
                if row["slot"] in calls else {"assignment": row, "state": "not_started"} for row in assignments]

    monkeypatch.setattr(native_successor.experiments, "run", run)
    monkeypatch.setattr(native_successor.retainer_qualification, "_records", rows)
    before = native_successor.dispatch(root)
    assert native_successor.dispatch(root) == before
    assert calls == ["65501-reference-B"]
    closing = native_successor.settle(root)
    assert native_successor.settle(root) == closing
    assert closing["registered"] == 3 and closing["states"]["not_started"] == 2
    assert closing["real_usage"]["physical_launches"] == closing["native_runs"] == 1
    assert closing["released_physical_allocation"] == 2
    assert closing["project_remaining"]["physical_launches"] == 3629


def test_batch5_d1_uses_two_fresh_reference_and_target_layouts(tmp_path):
    spec = v3_batch4_downstream.d1_spec(tmp_path, Path("outputs/v3-batch4/retainer-development-3/budget.json"),
                                      batch5=True)
    review = first_program_worker.preflight(spec)
    assert not review["eligible"]
    assert all(not row["parent_has_complete_route"] for row in review["requests"].values())
    assert {row["seed"] for row in spec["requests"]} == set(native_successor.TARGET_LAYOUTS)
    assert {row["seed"] for row in spec["reference_plan"]["requests"]} == set(native_successor.REFERENCE_LAYOUTS)
    assert all(target["workorder"] == reference["workorder"] for target in spec["requests"]
               for reference in spec["reference_plan"]["requests"])


def test_native_append_lookup_preserves_parent_and_requires_the_scoped_condition(tmp_path):
    design = native_promotion.design(Path("outputs/v3-batch4/retainer-development-3/budget.json"))
    binding = design["promotion"]
    freeze_json(tmp_path / "decision.json", {**binding, "accepted": True})
    scope = binding["scope"]
    route = (scope["task"], scope["goal"], scope["api"])
    candidate = frozen_capability.lookup(*route, version_root=tmp_path, condition=scope["condition"])
    assert candidate.version == binding["candidate"]["version"]
    with pytest.raises(frozen_capability.CapabilityError, match="incompatible goal"):
        frozen_capability.lookup(*route, version_root=tmp_path, condition="returning")
    parent = binding["parent"]
    original = frozen_capability.lookup(parent["task"], parent["goal"], parent["api"], version_root=tmp_path)
    assert original.version == parent["version"]
    assert binding["affected_old_cells"] == []


@pytest.mark.parametrize(("profile", "requires_set_grippers"), [
    (OPENING_FEEDBACK, False),
    (BOUNDED_RETAINED_RELEASE, True),
    (PAIRED_UNLOAD, True),
])
def test_native_append_declares_the_frozen_program_gripper_tool(tmp_path, monkeypatch, profile, requires_set_grippers):
    control = {"control_profile": profile, "c_profile": PUBLIC_FEEDBACK}
    freeze_json(tmp_path / "registration.json", {
        "id": "candidate", "kind": native_successor.KIND, "evidence_class": "native",
        "task_version": native_successor.VERSION, "scoring_version": native_successor.SCORING_VERSION,
        "control": control,
    })
    freeze_json(tmp_path / "budget.json", {
        "registration_id": "candidate", "status": "closed", "project_remaining": {"physical_launches": 3464},
        "unresolved": 0, "outstanding_reservation": 0,
    })
    program = tmp_path / "programs" / "C.py"
    program.parent.mkdir()
    program.write_text(source_for("C", **control), encoding="utf-8")
    parent = frozen_versions._legacy_capability()
    monkeypatch.setattr(native_promotion, "_old_grid", lambda _: (parent, {}))
    monkeypatch.setattr(native_successor, "complete_support",
                        lambda *args, **kwargs: ({}, [{"sampling": {"retainer_side_view": True}}]))
    _, _, promotion = native_promotion._candidate(
        tmp_path, goal=LEFT, condition="returning", action="C", version="test-returning",
    )
    tools = (*parent.required_tools, "set_grippers") if requires_set_grippers else parent.required_tools
    assert promotion["candidate"]["required_tools"] == list(tools)


def test_native_route_catalogue_selects_both_goals_and_rejects_overlap(tmp_path):
    archived = Path("outputs/v3-batch6/retainer-promotion-right-v8/version")
    right = read(archived / "decision.json")
    left = tmp_path / "left"
    version = "test-accepted-left"
    freeze_json(left / "decision.json", {
        **right, "scope": {**right["scope"], "goal": LEFT}, "active_version": version,
        "candidate": {**right["candidate"], "goal": LEFT, "version": version},
    })
    combined = tmp_path / "routes"
    with pytest.raises(ValueError, match="distinct accepted scopes"):
        native_promotion.combine(combined, archived, archived)
    native_promotion.combine(combined, archived, left)
    for goal, expected in ((LEFT, version), (right["scope"]["goal"], right["active_version"])):
        route = ("retainer", goal, right["scope"]["api"])
        assert frozen_capability.lookup(*route, version_root=combined, condition="retained").version == expected
        for condition in (None, "returning"):
            with pytest.raises(frozen_capability.CapabilityError, match="incompatible goal"):
                frozen_capability.lookup(*route, version_root=combined, condition=condition)
    parent = right["parent"]
    assert frozen_capability.lookup(parent["task"], parent["goal"], parent["api"],
                                    version_root=combined).version == parent["version"]


def test_native_route_catalogue_preserves_retained_when_adding_returning(tmp_path):
    retained_root = Path("outputs/v3-batch6/retainer-promotion-right-v8/version")
    retained = read(retained_root / "decision.json")
    returning_root = tmp_path / "returning"
    returning_version = "test-accepted-returning"
    freeze_json(returning_root / "decision.json", {
        **retained, "scope": {**retained["scope"], "condition": "returning"}, "active_version": returning_version,
        "candidate": {**retained["candidate"], "version": returning_version},
    })
    combined = tmp_path / "routes"
    native_promotion.combine(combined, retained_root, returning_root)
    route = tuple(retained["scope"][field] for field in ("task", "goal", "api"))
    assert frozen_capability.lookup(
        *route, version_root=combined, condition="retained",
    ).version == retained["active_version"]
    assert frozen_capability.lookup(
        *route, version_root=combined, condition="returning",
    ).version == returning_version
    with pytest.raises(frozen_capability.CapabilityError, match="incompatible goal"):
        frozen_capability.lookup(*route, version_root=combined)


@pytest.mark.parametrize(("constraints", "expected"), [
    (["step_limit"], "failed"),
    (["wall_timeout"], "failed"),
    (["outside_ingress_corridor"], "violation"),
])
def test_reference_counts_limits_as_failures_and_process_violations_separately(tmp_path, constraints, expected):
    row = {"state": "verified", "verified": True, "success": False, "constraint": True, "constraints": constraints}
    assert native_successor._state(row, tmp_path) == expected


def test_full_successor_registration_freezes_workers_and_confirmation_grid(tmp_path):
    parent = tmp_path / "parent.json"
    freeze_json(parent, {"status": "closed", "unresolved": 0, "outstanding_reservation": 0,
                         "project_remaining": {"physical_launches": 3562}})
    partition = native_successor.SHORT_CONFIRMATION
    grids = product((5550, 5551), CONDITIONS, DIRECTIONS, ("C",))
    requests = [native_successor.request(goal, condition, seed, action, partition, side_view=True)
                for seed, condition, goal, action in grids]
    review = {"hypothesis": "Observe native complete successors", "criteria": ["Full delivery in each cell"],
              "minimum_compliant": 8}
    design = {"parent": parent, "registration_id": "test-full-confirmation", "partition": partition,
              "requests": requests, "control": {"control_profile": EGRESS_CONTACT, "c_profile": PUBLIC_FEEDBACK},
              "workers": 2, "renderer_threads": 1, "technical_review": review}
    with pytest.raises(ValueError, match="distinct registered slots"):
        native_successor.prepare(tmp_path / "invalid", **{**design, "requests": [*requests[:-1], requests[0]]})
    root = tmp_path / "confirmation"
    native_successor.prepare(root, **design)
    result = native_successor.read_frozen(root)
    assert result["technical_review"] == review
    assert result["states"]["not_started"] == 8
    assert result["physical_authority"] == 0
    registration = read(root / "registration.json")
    assert registration["workers"] == 2
    assert registration["backend_environment"]["LP_NUM_THREADS"] == "1"
    assert all(row["sampling"] == {"retainer_side_view": True} for row in registration["requests"])
    assert (root / "frozen-source" / "geoevo.native_successor.py").is_file()


def test_batch6_reference_requires_matching_full_native_support(tmp_path, monkeypatch):
    parent = tmp_path / "parent.json"
    freeze_json(parent, {"status": "closed", "unresolved": 0, "outstanding_reservation": 0,
                         "project_remaining": {"physical_launches": 3562}})
    seed = native_successor.BATCH6_REFERENCE_LAYOUTS[0]
    control = {"control_profile": EGRESS_CONTACT, "c_profile": PUBLIC_FEEDBACK}
    root = tmp_path / "reference"
    draft = native_successor.reference_design(parent, seed, LEFT, "returning", control, batch=6, side_view=True)
    with pytest.raises(ValueError, match="require same-workorder complete"):
        native_successor.prepare(root, **draft)

    origin = tmp_path / "original"
    partition = native_successor.FULL_DEVELOPMENT
    prior = native_successor.request(LEFT, "returning", 5550, "A", partition, side_view=True)
    native_successor.prepare(
        origin, parent=parent, registration_id="test-full-develop", partition=partition, control=control,
        requests=[native_successor.request(LEFT, "returning", seed, role, partition, side_view=True)
                  for seed, role in product(range(5550, 5554), ("A", "C"))],
        technical_review={"hypothesis": "Confirm complete native support", "criteria": ["Complete tight handoff"],
                          "minimum_compliant": 1},
    )
    score = dict.fromkeys(("predecessor_met", "native_ready", "opening_continued", "successor_success",
                           "final_clear"), True)
    rows = [{"assignment": prior, "native_score": {**score, "entry_step": 300, "lift_step": 340, "place_step": 480},
             "disposition": "compliant", "seed": prior["seed"], "run_id": "run-original", "receipt": "fixture",
             "scoring_version": native_successor.SCORING_VERSION}]
    monkeypatch.setattr(native_successor, "closed_rows", lambda *_args: rows)
    with pytest.raises(ValueError, match="preserve the proven controller"):
        readout_mismatch = native_successor.reference_design(parent, seed, LEFT, "returning", control, batch=6,
                                                            support=origin)
        native_successor.prepare(root, **readout_mismatch)
    native_successor.prepare(root, **draft, reference_support=str(origin))
    config = read(root / "registration.json")
    assert (set(native_successor.BATCH6_TARGET_LAYOUTS) | {prior["seed"]}).issubset(config["formal_excluded_seeds"])
    assert [row["run_id"] for row in config["reference_support"]["native_complete_successors"]] == ["run-original"]


def test_frozen_successor_settlement_counts_timeout_tail_outside_worker(tmp_path, monkeypatch):
    cases, rows = {}, []
    for n, wall_s in enumerate((210.070787, 210.08799), start=1):
        slot, run_id = f"slot-{n}", f"run-{n}"
        path = tmp_path / slot / "receipt.json"
        freeze_json(path, {"status": "wall_timeout", "termination_reason": "wall_timeout", "exit_code": None,
                           "timeout_s": 210, "run_id": run_id, "wall_s": wall_s})
        rows.append({"state": "terminal_failure", "termination": "wall_timeout", "run_id": run_id, "wall_s": wall_s,
                     "receipt": str(path), "assignment": {"slot": slot, "timeout_s": 210}})
        cases[slot] = {"state": "terminal", "receipt": path.relative_to(tmp_path).as_posix()}
    config = {"id": "timed-confirmation", "partition": native_successor.PROMOTION, "parent_settlement": "original",
              "project_remaining_at_start": {"physical_launches": 10}, "limits": native_successor._limits(rows)}
    freeze_json(tmp_path / "registration.json", config)
    result = {"physical": {"physical_launches": 2, "native_run_ids_unique": 2, "unresolved_attempts": 0,
                           "observed_cost": {"wall_s": 420.158777, "steps_executed": 1361}, "cases": cases},
              "rows": rows, "decision": "failed", "registered": 2, "states": {"failed": 2, "inflight": 0, "unresolved": 0}}
    monkeypatch.setattr(native_successor, "read_frozen", lambda _: result)
    closed = native_successor.settle(tmp_path, verify_frozen=True)
    assert closed["decision"] == "failed"
    assert closed["real_usage"]["worker_seconds"] == 420.0
    assert closed["worker_time"]["receipt_wall_s"] == 420.158777
    assert closed["worker_time"]["supervisor_overhead_s"] == .158777
    assert closed["worker_time"]["wall_timeout_receipts"][0]["run_id"] == "run-1"
    assert read(tmp_path / "report.json") == result
    assert native_successor.settle(tmp_path, verify_frozen=True) == closed

    rows[0]["state"] = "verified"
    assert native_successor.worker_time(tmp_path, result)["worker_seconds"] == 420.070787
    with pytest.raises(ValueError, match="exceeds its registration"):
        native_successor._closure(tmp_path, config, result)
