"""Build batch-five and batch-six D0/D1 preflights from closed evidence and a licensed route."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from geoevo import d0_study, first_program_worker, open_actor, open_budget, v3_batch4_downstream
from geoevo import open_actor_ledger as ledger
from geoevo import open_actor_provider as provider
from geoevo.alignment_study import freeze_json
from geoevo.d0_preflight import _ints, partition_index
from geoevo.m3_supplement import read

ALLOCATIONS = {ledger.FIRST_PROGRAM: {"calls": 8, "input": 400_000, "output": 80_000},
               ledger.FORMAL_D0: ledger.D0_LIMITS}
D0_SLOTS = {"same-data": 414, "same-budget": 894}


def route_review(path):
    """Check locally held authorization and provider evidence without a model request."""
    if path is None:
        return {
            "state": "missing_licensed_route", "archived_route": v3_batch4_downstream.provider_review(),
            "required_capabilities": list(provider.REQUIRED_CAPABILITIES), "model_entries": 0,
        }
    path = path.resolve()
    record = read(path)
    if (record.get("cost_scope") not in ("local", "previously_approved_no_additional_charge")
            or not isinstance(record.get("authority_ref"), str) or not record["authority_ref"].strip()):
        raise ValueError("Identify the local or previously approved zero-additional-charge route")
    actor = {**record["actor"], "backend": provider.BOUNDED}
    provider.validate(actor)
    if not all(provider.study_bounds(actor, limit["calls"], limit) for limit in ALLOCATIONS.values()):
        raise ValueError("Provider bounds exceed the per-submission or aggregate study limit")
    executable = Path(actor["provider"]["command"][0])
    capability_path = path.parent / record["capability_evidence"]
    capability = read(capability_path)
    check = provider.detect(actor, lambda _config, _operation: capability)
    ready = check["admitted"] and executable.is_file() and os.access(executable, os.X_OK)
    return {"state": "bound" if ready else "route_preflight_failed", "route": str(path),
            "cost_scope": record["cost_scope"], "authority_ref": record["authority_ref"],
            "executable_available": executable.is_file() and os.access(executable, os.X_OK),
            "capability_evidence": str(capability_path), "check": check, "model_entries": 0}


def actor_for(route, root, allocation):
    if route["state"] != "bound":
        return None
    actor = read(Path(route["route"]))["actor"]
    config = {"max_input_bytes": v3_batch4_downstream.PROMPT_BYTE_LIMIT,
              "max_output_bytes": v3_batch4_downstream.REPLY_BYTE_LIMIT,
              **actor, "backend": provider.BOUNDED, "batch_allocation": allocation,
              "batch_ledger": str(root.resolve() / "actor-ledger.json"),
              **{field: ALLOCATIONS[allocation][key] for key, field in ledger.LIMIT_FIELDS.items()}}
    open_actor.validate_config(config, slots=ALLOCATIONS[allocation]["calls"])
    return config


def _d1_layouts(intervals):
    layouts = tuple(tuple(range(intervals[phase][0], intervals[phase][1] + 1)) for phase in ("reference", "d1"))
    if any(len(panel) != 2 for panel in layouts) or set(layouts[0]) & set(layouts[1]):
        raise ValueError("Register two independent layouts for each of D1 reference and first attempt")
    return layouts


def prepare(root, parent, partitions, p1_archive, *, route_path=None, source_block=None, references=(), control=None,
            batch=5, parent_version_root=None, side_view=None, additional_excluded=(), provider_audit=None,
            reference_origin=None, current_version_root=None):
    """Save specs for the normal stages without reserving their physical or model budgets."""
    root = root.resolve()
    parent = parent.resolve()
    balance = open_budget.closed_project_balance(read(parent))
    layout_index = read(partitions)
    excluded = sorted(set().union(layout_index["excluded_seeds"], additional_excluded, *partition_index().values()))
    intervals = layout_index["batch_partition_intervals"]
    d1_options = {}
    if batch == 6:
        layouts = _d1_layouts(intervals)
        d1_options = {"independent_layouts": layouts, "registration_id": "v3-batch6-retainer-d1-first-attempt-v1"}
    route = route_review(route_path)
    if provider_audit is not None:
        route["local_route_audit"] = str(provider_audit.resolve())
    d1_root, d0_root = root / "d1", root / "d0"
    spec = v3_batch4_downstream.d1_spec(
        root, parent, p1_archive=p1_archive if source_block else None, source_block=source_block,
        actor=actor_for(route, d1_root, ledger.FIRST_PROGRAM), control=control,
        batch5=True, reference_archives=references, excluded_layouts=excluded,
        parent_version_root=parent_version_root, side_view=side_view, reference_origin=reference_origin,
        current_version_root=current_version_root, **d1_options,
    )
    spec["provider_route_evidence"] = route
    if batch == 6:
        spec["record_source_citations"] = True
    if current_version_root is None:
        d1 = first_program_worker.prepare(d1_root, spec)
    else:
        d1 = {"preflight": first_program_worker.preflight(spec), "registration_id": spec["id"],
              "physical_authority": 0}
    freeze_json(root / "d1-spec.json", spec)

    lower, upper = intervals["d0"]
    formal = d0_study.formal_config(
        p1_archive, parent, actor_for(route, d0_root, ledger.FORMAL_D0) or {},
        registration_id=f"v3-batch{batch}-retainer-d0-formal-v1", first_seed=lower,
    )
    if batch == 6:
        formal["aspire_search_waves"] = list(d0_study.ASPIRE_SEARCH_WAVES)
        reference_layouts, target_layouts = layouts
        excluded = sorted(set(excluded).union(reference_layouts, target_layouts))
    layouts = {value for value in _ints(formal["blocks"]) if value >= lower}
    if layouts.intersection(excluded) or max(layouts) > upper:
        raise ValueError("Formal D0 layout catalogue leaves its independent partition")
    formal.update(excluded_layouts=excluded, provider_route_evidence=route)
    freeze_json(root / "d0-formal-plan.json", formal)
    planned = {
        stage: sum(2 * (block[stage]["source_pairs"] + 4) * len(block[stage]["pools"])
                   + len(block[stage]["targets"]) * 2 * len(d0_study.ROLES) + d0_study.PROPOSALS + 1
                   for block in formal["blocks"].values()) for stage in d0_study.STAGES
    }
    if planned != D0_SLOTS:
        raise ValueError("D0 stage denominators differ from the operator's authorization")
    p1_gate = {"state": "passed"}
    try:
        d0_study.closed_p1(p1_archive.resolve())
    except ValueError as exc:
        p1_gate = {"state": "held", "reason": str(exc)}
    if current_version_root is None and p1_gate["state"] == "passed" and route["state"] == "bound":
        formal_preflight = d0_study.prepare(d0_root, formal)
    else:
        formal_preflight = {"physical_authority": 0}
    result = {"parent_settlement": str(parent), "parent_balance": balance, "provider": route, "d1": d1,
              "formal_d0": {"stage_slots": planned, "p1": p1_gate, "preflight": formal_preflight,
                            "source_blocks": list(formal["blocks"]), "candidate_programs_per_block_stage": 8,
                            "plan": str(root / "d0-formal-plan.json")}}
    freeze_json(root / "preflight.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--partitions", type=Path, required=True)
    parser.add_argument("--p1", type=Path, required=True)
    parser.add_argument("--source-block")
    parser.add_argument("--reference", type=Path, action="append", default=[])
    parser.add_argument("--control-registration", type=Path)
    parser.add_argument("--route", type=Path)
    parser.add_argument("--batch", type=int, choices=(5, 6), default=5)
    parser.add_argument("--parent-version-root", type=Path)
    parser.add_argument("--side-view", action="store_true", default=None)
    args = parser.parse_args()
    registration = read(args.control_registration) if args.control_registration else {}
    control = d0_study._control(registration.get("control", registration))
    side_view = args.side_view
    if args.batch == 6 and side_view is None:
        side_view = registration.get("retainer_side_view")
        if side_view is None:
            requests = registration.get("requests", ())
            side_view = v3_batch4_downstream.public_side_view(requests.values() if isinstance(requests, dict) else requests)
    print(json.dumps(prepare(args.output_root, args.parent, args.partitions, args.p1, route_path=args.route,
                             source_block=args.source_block, references=args.reference, control=control,
                             batch=args.batch, parent_version_root=args.parent_version_root, side_view=side_view),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
