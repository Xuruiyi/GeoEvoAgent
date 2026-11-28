"""Prepare P1, D1 and D0 successor terms without reserving research resources."""

import argparse
import json
from pathlib import Path

from geoevo import (
    d0_study,
    first_program_worker,
    native_successor,
    open_actor_ledger,
    v3_batch5_downstream,
)
from geoevo.alignment_study import freeze_json
from geoevo.m3_supplement import read
from geoevo.v3_batch4_downstream import _actor_terms
from geoevo.v3_batch7_report import BATCH

PRIOR = Path("outputs/v3-batch6")
PYTHON = ".venv-robosuite/bin/python"


def _native_limits(slots):
    return {"physical_launches": slots, "control_steps": slots * 1100, "worker_seconds": slots * 210}


def prepare(root, parent, partitions, p1_archive, *, version_root, support=None, source_block=None,
            references=(), route=None, batch_root=BATCH, provider_audit=None, p1_plan=None, current_version_root=None):
    root = root.resolve()
    p1_plan = p1_plan or PRIOR / "retainer-p1-plan.json"
    archived = PRIOR / "downstream/final"
    if support is None:
        control = d0_study._control(read(PRIOR / "retainer-return-clearance/registration.json")["control"])
    else:
        origin, _ = native_successor.complete_support(support, goal="retainer_pick_from_left", condition="returning")
        control = origin["control"]
    layout_index = read(partitions)
    newly_seen = set().union(*(layout_index.get(key, ()) for key in (
        "batch7_seen_seeds", "batch8_seen_seeds", "batch9_seen_seeds", "future_batches_exclude",
    )))
    report = v3_batch5_downstream.prepare(root, parent, partitions, p1_archive, route_path=route,
                                          source_block=source_block, references=references, control=control,
                                          batch=6, parent_version_root=version_root, side_view=True,
                                          additional_excluded=newly_seen, provider_audit=provider_audit,
                                          reference_origin=support, current_version_root=current_version_root)
    spec = read(root / "d1-spec.json")
    old_d1 = read(archived / "d1-spec.json")
    d0 = read(root / "d0-formal-plan.json")
    old_d0 = read(archived / "d0-formal-plan.json")
    if (spec["requests"] != old_d1["requests"] or spec["reference_plan"]["requests"] != old_d1["reference_plan"]["requests"]
            or d0["blocks"] != old_d0["blocks"] or d0["aspire_search_waves"] != old_d0["aspire_search_waves"]):
        raise ValueError("The new preflight changes the existing D1 or D0 independent layout catalogue")
    d1_report = report["d1"]["preflight"]
    gaps = []
    if not d1_report["qualified_source_contexts_available"]:
        gaps.append("independently_confirmed_public_source_block")
    if any(not row["public_primitives_sufficient"] for row in d1_report["requests"].values()):
        gaps.append("complete_independent_left_returning_reference_on_both_layouts")
    if any(row["parent_has_complete_route"] for row in d1_report["requests"].values()):
        gaps.append("parent_library_already_has_complete_route")
    route_ready = report["provider"]["state"] == "bound"
    if not route_ready:
        gaps.append("bounded_public_provider_route")
    d0_gaps = ([] if report["formal_d0"]["p1"]["state"] == "passed" else ["closed_native_p1_meeting_d0_thresholds"])
    if not route_ready:
        d0_gaps.append("bounded_strong_ASPIRE_provider_route")
    next_prepare = [
        PYTHON, "-m", f"geoevo.{batch_root.name.replace('-', '_')}_downstream", "--output-root", "<new-preflight-root>",
        "--parent", "<latest-closed-budget>", "--partitions", str(partitions), "--p1", str(p1_archive),
        "--version-root", str(version_root), "--route", "<licensed-route-configuration>",
    ]
    if batch_root != BATCH:
        next_prepare.extend(("--p1-plan", str(p1_plan)))
    if provider_audit is not None:
        next_prepare.extend(("--provider-audit", str(provider_audit)))

    terms = {
        "parent_settlement": report["parent_settlement"],
        "project_remaining": report["parent_balance"],
        "current_batch_execution_authority": 0,
        "p1": {
            "plan": str(p1_plan), "limits": _native_limits(258), "source_blocks": 3,
            "model_limits": dict.fromkeys(("calls", "input", "output"), 0),
            "gate": "closed_passing_native_8_8_24_qualification_and_discriminating_source_preflight",
            "first_command_after_gate": [
                PYTHON, "-m", "geoevo.retainer_p1", "--archive", str(p1_archive), "prepare",
                "--config", str(p1_plan), "--admission", str(batch_root / "qualification-admission/admission.json"),
            ],
        },
        "d1": {
            "plan": str(root / "d1-spec.json"), "limits": _native_limits(8),
            "provider": _actor_terms(v3_batch5_downstream.ALLOCATIONS[open_actor_ledger.FIRST_PROGRAM],
                                     open_actor_ledger.FIRST_PROGRAM),
            "gaps": gaps, "context_roles": list(first_program_worker.CONTEXT_ROLES),
            "reference_plan": {"layouts": spec["reference_plan"]["reference_layouts"],
                               "readback": spec["reference_plan"]["archive_readback"],
                               "complete_workorder_support": str(support) if support else None,
                               "visibility": "host_only"},
            "first_command_after_gate": [
                *next_prepare, "--source-block", "<independently-confirmed-P1-block>",
                "--support", "<complete-left-returning-archive>",
                "--reference", "<closed-reference-66501>", "--reference", "<closed-reference-66502>",
            ],
            "approval_template": [
                PYTHON, "-m", "geoevo.first_program_worker", "--archive", "<new-preflight-root>/d1", "approval-template",
            ],
        },
        "d0": {
            "plan": str(root / "d0-formal-plan.json"), "limits": _native_limits(1308),
            "stage_slots": report["formal_d0"]["stage_slots"], "source_blocks": report["formal_d0"]["source_blocks"],
            "provider": _actor_terms(open_actor_ledger.D0_LIMITS, open_actor_ledger.FORMAL_D0), "gaps": d0_gaps,
            "minimum_effect": {"positive_every_block": True, "mean_net_compliant_out_of_8": 2},
            "first_command_after_gate": next_prepare,
            "approval_template": [
                PYTHON, "-m", "geoevo.d0_study", "--archive", "<new-preflight-root>/d0", "approval-template",
            ],
        },
    }
    if current_version_root is not None:
        terms["d1"]["first_command_after_gate"] = [
            *next_prepare, "--source-block", "<independently-confirmed-P1-block>",
            "--support", str(support), *(item for path in references for item in ("--reference", str(path))),
        ]
        terms["d1"]["worker_prepare"] = [
            PYTHON, "-m", "geoevo.first_program_worker", "prepare", "--archive", str(root / "d1"),
            "--spec", str(root / "d1-spec.json"),
        ]
        terms["d1"]["source_gate"] = d1_report["source_gate"]
        terms["d0"]["worker_prepare_after_next_approval"] = [
            PYTHON, "-m", "geoevo.d0_study", "--archive", str(root / "d0"),
            "prepare", "--spec", str(root / "d0-formal-plan.json"),
        ]
    freeze_json(root / "next-authorization-terms.json", terms)
    return terms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--partitions", type=Path, default=BATCH / "layout-exclusions.json")
    parser.add_argument("--p1", type=Path, default=BATCH / "p1")
    parser.add_argument("--version-root", type=Path, default=PRIOR / "retainer-promotion-right-v8/version")
    parser.add_argument("--support", type=Path)
    parser.add_argument("--reference", type=Path, action="append", default=[])
    parser.add_argument("--source-block")
    parser.add_argument("--route", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output_root, args.parent, args.partitions, args.p1, version_root=args.version_root,
                             support=args.support, source_block=args.source_block, references=args.reference,
                             route=args.route), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
