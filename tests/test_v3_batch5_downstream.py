"""The fifth-batch plans remain consumable without spending a model entry."""

from pathlib import Path
import sys

from geoevo import open_actor_ledger as ledger
from geoevo import open_actor_provider as provider
from geoevo import v3_batch7_downstream, v3_batch8_downstream
from geoevo.alignment_study import freeze_json
from geoevo.m3_supplement import read
from geoevo.v3_batch5_downstream import actor_for, prepare, route_review


def test_bound_route_requires_every_provider_capability(tmp_path):
    actor = {"backend": provider.BOUNDED, "model": "offline-contract-example", "reasoning_effort": "none",
             "timeout_s": 60, "provider": {"identity": "offline-evidence",
             "command": [sys.executable], "bounds": provider.STUDY_SUBMISSION_LIMITS}}
    limits = {"calls": 1, "input": 60_000, "output": 10_000}
    assert not provider.study_bounds({**actor, "provider": {**actor["provider"], "bounds": limits}}, 1, limits)
    route = tmp_path / "route.json"
    freeze_json(route, {"actor": actor, "cost_scope": "local", "authority_ref": "fixture-evidence-only",
                        "capability_evidence": "capabilities.json"})
    evidence = provider.contract(actor)
    check = tmp_path / "capabilities.json"
    freeze_json(check, evidence)
    assert route_review(route)["state"] == "route_preflight_failed"
    check.unlink()
    freeze_json(check, evidence | dict.fromkeys(provider.REQUIRED_CAPABILITIES, True))
    reviewed = route_review(route)
    assert reviewed["state"] == "bound" and reviewed["model_entries"] == 0
    d1 = actor_for(reviewed, tmp_path / "d1", ledger.FIRST_PROGRAM)
    d0 = actor_for(reviewed, tmp_path / "d0", ledger.FORMAL_D0)
    assert d1["max_calls"] == 8 and d1["max_model_input"] == 400_000
    assert d0["max_calls"] == 96 and d0["max_model_output"] == 960_000


def test_fifth_batch_blueprint_holds_for_source_and_provider(tmp_path):
    partitions = tmp_path / "partitions.json"
    freeze_json(partitions, {"excluded_seeds": [65001, 65002], "batch_partition_intervals": {"d0": [76001, 80999]}})
    parent = Path("outputs/v3-batch4/retainer-development-3/budget.json")
    review = prepare(tmp_path / "downstream", parent, partitions, tmp_path / "p1")
    assert review["provider"]["state"] == "missing_licensed_route"
    assert set(review["d1"]["preflight"]["requests"]) == {
        f"{seed}-{role}" for seed in (65601, 65602) for role in (
            "no-persistent-experience", "balanced-effects", "dec-effects", "strong-program-library",
        )
    }
    assert review["d1"]["physical_authority"] == 0
    assert review["formal_d0"]["stage_slots"] == {"same-data": 414, "same-budget": 894}
    assert review["formal_d0"]["p1"]["state"] == "held"


def test_sixth_batch_prepares_new_layouts_without_reserving_resources(tmp_path):
    partitions = tmp_path / "partitions.json"
    freeze_json(partitions, {"excluded_seeds": [65501, 65502, 65601, 65602],
                             "batch_partition_intervals": {"reference": [66501, 66502], "d1": [66611, 66612],
                                                           "d0": [81001, 85999]}})
    parent = Path("outputs/v3-batch5/retainer-promotion/budget.json")
    root = tmp_path / "downstream"
    review = prepare(root, parent, partitions, tmp_path / "p1", batch=6, side_view=True)
    d1 = read(root / "d1-spec.json")
    d0 = read(root / "d0-formal-plan.json")
    assert {row["seed"] for row in d1["requests"]} == {66611, 66612}
    assert d1["reference_plan"]["reference_layouts"] == [66501, 66502]
    assert all(row["sampling"] == {"retainer_side_view": True}
               for row in d1["requests"] + d1["reference_plan"]["requests"])
    assert d1["record_source_citations"]
    assert {66501, 66502, 66611, 66612} <= set(d0["excluded_layouts"])
    assert d0["aspire_search_waves"] == [4, 4]
    assert review["formal_d0"]["stage_slots"] == {"same-data": 414, "same-budget": 894}
    assert review["parent_balance"]["physical_launches"] == 3562
    assert not review["d1"]["preflight"]["eligible"]
    assert not list(root.rglob("budget.json"))


def test_eighth_batch_binds_new_exclusions_and_route_inventory_to_both_mother_plans(tmp_path):
    prior = Path("outputs/v3-batch7")
    audit = tmp_path / "route-audit.json"
    v3_batch8_downstream.audit_local(audit)
    layouts = tmp_path / "layouts.json"
    seen = 87999
    freeze_json(layouts, {**read(prior / "layout-exclusions.json"), "batch8_seen_seeds": [seen]})
    root = tmp_path / "downstream"
    terms = v3_batch7_downstream.prepare(
        root, prior / "rebound-face2/budget.json", layouts, tmp_path / "p1",
        version_root=prior / "retained-routes", batch_root=v3_batch8_downstream.BATCH, provider_audit=audit,
    )
    for plan in ("d1-spec.json", "d0-formal-plan.json"):
        specification = read(root / plan)
        assert seen in specification["excluded_layouts"]
        assert specification["provider_route_evidence"]["local_route_audit"] == str(audit)
    assert terms["d1"]["reference_plan"]["layouts"] == [66501, 66502]
    assert terms["d0"]["stage_slots"] == {"same-data": 414, "same-budget": 894}
    assert terms["current_batch_execution_authority"] == 0
    assert not list(root.rglob("budget.json"))
