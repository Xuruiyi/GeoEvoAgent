"""Recompute three archived mechanism comparisons without simulation or model calls."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo import (
    gate_access_f,
    gate_egress_observations,
    gate_egress_program,
    retainer_h3_analysis,
)
from geoevo.comparison_evidence import (
    TIME_RESOLUTION,
    action_comparison,
    compare_registered,
    endpoint,
)
from geoevo.h3_archive_comparison import _retainer_source
from geoevo.h3_archive_evidence import ranking
from geoevo.m3_report import read
from geoevo.m3_supplement import planned_requests
from geoevo.retainer_report import MIN_READOUT_RESOLUTION_M, REPORT_VERSION
from geoevo.retainer_task import GOAL as RETAINER_GOAL
from geoevo.retainer_task import VERSION as RETAINER_VERSION

OUTPUTS = Path("outputs")


def _retainer(outputs: Path) -> dict:
    root = outputs / "h3-retainer"
    panel = root / "confirmation"
    registration = read(panel / "registration.json")
    stage = registration["active_stage"]
    requests = planned_requests(registration, stage, goal=RETAINER_GOAL, version=RETAINER_VERSION)
    if len(requests) != 64 or [asdict(item) for item in requests] != read(panel / "schedule.json"):
        raise ValueError("Retainer confirmation differs from the registered 64 requests")
    expected = [tuple(key) for key in registration["stages"][stage]["cells"]]
    raw = retainer_h3_analysis.report(root)
    archive_path = outputs / "h3-archive-comparison/manifest.json"
    origin = read(archive_path)["retainer"]
    sources, _, _, source_matches = _retainer_source(origin, root)
    source_ranking = {u: ranking(rows, origin["q_order"], u) for u, rows in sources.items()}
    if not source_matches or any(
        source_ranking[u]["choice"] != registration["choices"][u] for u in ("feedback", "indexed")
    ):
        raise ValueError("Retainer source choices differ from the frozen choices")
    labels = {
        "reselect": "feedback_reselect", "keep": "feedback_carry",
        "indexed_old": "indexed_carry", "indexed_reselected_q": "indexed_reselect",
    }
    roles = {label: {} for label in labels}
    pairs = {(row["seed"], row["condition"]): row for row in raw["pairs"]}
    by_slot = {item.slot: item for item in requests}
    for key in expected:
        for role, label in labels.items():
            cell = pairs[key]["members"][label]
            if not cell["verified"]:
                if cell["attempts"]:
                    last = cell["attempts"][-1]
                    roles[role][key] = {
                        "verified": False,
                        "state": "terminal_failure" if cell["state"] == "failed" else "unresolved",
                        "constraint": bool(cell["limit_hits"] or cell["physical_constraints"]),
                        "steps": cell["steps"], "tool_calls": last["cost"].get("tool_calls"),
                        "simulator_s": last["cost"].get("simulator_duration_s"),
                        "wall_s": last["cost"].get("wall_s"),
                        "receipt": None if not last["receipt"] else str(root / last["receipt"]),
                    }
                continue
            request = by_slot[cell["slot"]]
            value = endpoint(root / cell["selected_attempt"] / "receipt.json", assignment=asdict(request),
                             program=panel / "frozen-source" / f"{request.u}.py")
            timing = cell["timing"]
            q_public = timing["q_response_m"]
            threshold = registration["criteria"]["indexed_readout_threshold_m"]
            readout = None
            if (
                request.q != "empty" and q_public is not None
                and abs(q_public - threshold) >= MIN_READOUT_RESOLUTION_M
            ):
                readout = {"control_step": timing["q_after_step"], "value_m": q_public,
                           "kind": "indexed branch separated from threshold by 6 mm or more",
                           "indexed_threshold_m": threshold}
            value.update(
                success=cell["clean"], constraint=bool(cell["physical_constraints"] or cell["limit_hits"]),
                scoring_version=REPORT_VERSION, first_reliable_public_read=readout,
                pickup_public_read={"control_step": timing["pickup_readout_step"],
                                    "target_m": timing["pickup_target_m"]},
                successor={field: timing[field] for field in (
                    "successor_full_open_step", "successor_unload_step",
                    "native_first_bilateral_grasp_after_unload_step", "native_lift_step",
                    "native_stable_place_step", "native_final_clear",
                )},
            )
            if readout is None and timing["feedback_rebind_matches_unloaded_cube"]:
                value["first_reliable_public_read"] = {
                    "control_step": timing["pickup_readout_step"], "kind": "unloaded cube rebind",
                    "value_m": timing["pickup_target_m"],
                }
            roles[role][key] = value
    if registration["choices"]["feedback"] == "empty":
        roles["always_empty"] = roles["reselect"]
    else:
        roles["always_empty"] = {}

    def check(key, first, second, left, right):
        matched = pairs[key]["old_u_pair_verified" if first.startswith("indexed")
                             else "new_u_pair_matched"]
        if not matched:
            return {"matched": False}
        first_time, second_time = (pairs[key]["members"][labels[role]]["timing"] for role in (
            first, "reselect" if second == "always_empty" else second
        ))
        window = ((0, first_time["q_before_step"]), (0, second_time["q_before_step"]))
        actions = action_comparison(left, right, phases={"common_entry": window})
        return {"matched": True, "actions": actions}

    confirmation = compare_registered(expected, roles, (
        ("reselect", "keep"), ("reselect", "always_empty"), ("keep", "always_empty"),
        ("indexed_old", "indexed_reselected_q"),
    ), check)
    return {
        "source_ranking": source_ranking, "source_manifest": str(archive_path),
        "independent_selection": {
            "scope": "separate path set", "used_to_rank": False,
            "registered_slots": origin["independent_selection_slots"],
        },
        "frozen_confirmation": confirmation, "host_decision": raw["decision"],
        "registration": str(panel / "registration.json"),
        "timing_resolution": TIME_RESOLUTION | {
            "tool_readout_resolution": "control-step boundary",
            "successor_event_resolution": "control step; carrier overtravel checked per integration substep",
        },
        "attribution": "The recorded saving removes the short push with the same feedback U. "
        "An information-only intervention requires a separate question and supported counterfactual.",
    }


def _button(outputs: Path) -> dict:
    root = outputs / "gate-access-program/f"
    requests = gate_access_f.requests(root)
    evidence = gate_access_f.review(root)
    expected = [request.seed for request in requests]
    labels = {"nudge": "new_u_reselect", "B3-A-q": "new_u_keep", "empty": "new_u_always_empty"}
    roles = {name: {} for name in ("best_initial_complete", *labels.values())}
    by_seed = {item.seed: item for item in requests}
    records = [*evidence["new_slots"], *(row for rows in evidence["archive_slots"].values() for row in rows)]
    for i, row in enumerate(records):
        seed = row["seed"]
        initial = i < len(requests)
        role = "best_initial_complete" if initial else labels[row["q"]]
        if not row.get("receipt"):
            continue
        score = row.get("score", {})
        request = by_seed[seed]
        program = (root if initial else outputs / "decision-window-program/a") / "frozen-source" / f"{row['q']}.py"
        value = endpoint(Path(row["receipt"]), assignment=asdict(request) if initial else None, program=program)
        pair = read(Path(value["pair"])) if value["verified"] else {}
        value.update(
            verified=value["verified"] and bool(score) and row["status"] != "unresolved",
            success=row["status"] == "pass", constraint=bool(row.get("constraints"))
            or row["status"] in {"violation", "limit"},
            scoring_version="hard-button-15mm-integrator-readback",
            first_reliable_public_read=None,
            reported_q_readout={
                "value_m": pair.get("response"),
                "at_simulator_s": (pair.get("public_samples", {}).get("after_q") or {}).get("timestamp_s"),
                "valid_geometry_sample": pair.get("q_response", {}).get("valid"),
            },
            successor={field: score.get(field) for field in (
                "first_open", "first_button_contact", "first_9mm", "terminal_clearance_began", "terminal_clear",
            )},
        )
        if not value["verified"]:
            value["state"] = "unresolved"
        roles[role][seed] = value

    pairs = {(row["seed"], labels[row["ref_q"]]): row for row in evidence["new_and_archive_pairs"]}

    def check(seed, _left, role, first, second):
        match = pairs[seed, role]
        if not match["observed"]:
            return {"matched": False, "entry_checks": match.get("entry_checks"), "reason": match.get("reason")}
        before = round(read(Path(first["pair"]))["public_samples"]["before_q"]["timestamp_s"] * 20)
        actions = action_comparison(first, second, phases={"common_entry": ((0, before), (0, before))})
        return {"matched": True, "entry_checks": match["entry_checks"], "actions": actions,
                "original_comparison": match["delta_initial_minus_archive"]}

    return {
        "source_ranking": {
            "first_complete_program": "nudge → waypoints", "scope": "original initial v6 candidates",
            "basis": "The original v6 source pool is recorded separately. This seen panel tests "
            "equivalence to the measured fixed donor, rather than selecting from confirmation metrics.",
            "registration": read(root / "registration.json")["common_start_register"],
        },
        "independent_selection": {"scope": "No new independent selection in the seen-layout F supplement"},
        "frozen_confirmation": compare_registered(expected, roles, [
            ("best_initial_complete", role) for role in labels.values()
        ], check),
        "registration": str(root / "registration.json"), "timing_resolution": TIME_RESOLUTION,
        "attribution": "The hard-button source does not establish a threshold-qualified route decision. "
        "Native open, loaded press and clearance establish the measured successor.",
    }


def _egress(outputs: Path) -> dict:
    root = outputs / "gate-egress-program"
    panel = root / "entry-first"
    registration = read(panel / "registration.json")
    stage = registration["active_stage"]
    rows = gate_egress_program.review(root)["entry-first"]
    observation = gate_egress_observations.report(root)
    observed = {row["native_run_id"]: row for row in observation["rows"]}
    index = {row["run_id"]: row for row in read(root / "receipt-index.json")}
    by_condition = {}
    roles = {c: {} for c in registration["conditions"]}
    expected = list(dict.fromkeys(seed for seed, _ in registration["stages"][stage]["cells"]))
    for row in rows["slots"]:
        if not row["verified"]:
            continue
        ident = row["run_id"]
        record = index[ident]
        edge = observed[ident]
        if record["slot"] != row["slot"] or edge["slot"] != row["slot"]:
            raise ValueError("Egress observation or receipt index is bound to a different slot")
        receipt = root / record["receipt"]
        value = endpoint(receipt, program=panel / "frozen-source" / "empty-forward_first.py")
        readout = row["first_public_read"]
        value.update(
            success=row["entry"]["entry_qualified"], constraint=bool(row["physical_violations"]
                                                                      or row["constraints"]),
            scoring_version="diversion-gate-v4-egress-75:entry_qualified",
            first_reliable_public_read={
                **readout, "min_abs_m": registration["entry_criteria"]["public_chute_m"],
            } if row["entry"]["checks"]["public_chute_readout"] else None,
            selected_setting_direction=row["entry"]["direction"], actual_branch=row["actual_branch"],
            successor={
                "stopper_cleared": edge["stopper_cleared"], "frozen_support_departure": edge["support_departure"],
                "sampled_ramp_losses": edge["sampled_ramp_losses"], "fork": edge["fork"],
                "stable_receiver": edge["stable_receiver"], "physical_violations": edge["violations"],
                "final_hand_clear": row["final_hand_clear"],
            },
        )
        if value["run_id"] != ident or Path(value["run"]) != root / record["run"]:
            raise ValueError("Egress receipt index does not name the original run")
        roles[row["condition"]][row["seed"]] = value
        by_condition[row["condition"]] = value
    coverage = compare_registered(expected, roles, (
        ("linked", "reversed"),
    ), lambda _key, _left, _right, first, second: {
        "matched": rows["all_registered_entries_matched"], "entry_checks": rows["entry_pairs"],
        "actions": action_comparison(first, second),
        "contrast": "different hidden linkage; same programmed handle setting",
    })
    return {
        "source_ranking": {"scope": "registered first-wave reference geometry, no source ranking"},
        "independent_selection": {"scope": "independent admission not activated", "registered_slots": 8},
        "frozen_first_wave": coverage,
        "scored_entry_qualified": rows["metrics"]["entry_qualified"], "registered_slots": rows["denominator"],
        "first_wave_outcomes": rows["states"],
        "registered_direction": {c: row["selected_setting_direction"] for c, row in by_condition.items()},
        "registration": str(panel / "registration.json"),
        "timing_resolution": TIME_RESOLUTION | {"ramp_loss_scope": observation["scope"]},
        "attribution": "Opposite public signs were obtained after withdrawing and before release. "
        "The measured commands retained the same setting direction. The pair does not determine "
        "whether routing from the readout improves a complete request.",
    }


def report(outputs: Path = OUTPUTS) -> dict:
    return {
        "evidence_class": "historical_native", "new_simulations": 0, "new_experiment_model_entries": 0,
        "retainer": _retainer(outputs), "hard_button": _button(outputs), "gate_egress": _egress(outputs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=OUTPUTS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = report(args.outputs)
    if args.output:
        atomic_json(args.output, result)
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
