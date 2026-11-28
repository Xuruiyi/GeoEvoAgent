"""Public parametric pick-and-place orders and independent complete target scoring."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
from itertools import product
import math
from pathlib import Path

from geoevo import experiments
from geoevo import retainer_directional as native
from geoevo import retainer_directional_policy as policy
from geoevo import retainer_directional_score as scoring
from geoevo import v3_batch10_source as source
from geoevo.m3_supplement import read
from geoevo.retainer_task import TASK, host_constraints
from geoevo.task_intake import workorder_request
from geoevo.v3_batch10_consumer import compile_selector
from geoevo.workorder import validate_workorder

WORKER_MODULE = "geoevo.v3_batch10_target"
VERSION = "retainer-pick-combination-v1"
SCORING_VERSION = "retainer-pick-combination-host-v1"
CONDITIONS = native.CONDITIONS
MAX_STEPS, TIMEOUT_S = native.MAX_STEPS, native.TIMEOUT_S
GOALS = {"standard-side-pick": (policy.LEFT, .060, .070),
         "wide-side-pick": (policy.RIGHT, .084, .075)}
ARMS = ("C", "EFFECTS", "LIBRARY", "JOINT")


def public_workorder(goal):
    """Bind the same real successor to the requested opening envelope."""
    direction, opening, clearance = GOALS[goal]
    order = native.public_workorder(direction)
    order.update(task=WORKER_MODULE, goal=goal)
    order["targets"][0]["value"] = opening
    order["targets"].append({"metric": "unloaded_hand_payload_planar_separation", "object": "payload",
                             "unit": "m", "bound": "min", "value": clearance})
    order["instruction"] += (
        f" Maintain at least {opening * 100:.1f} cm of opening until lift."
        f" During the unloaded inspection, keep the tool center at least {clearance * 100:.1f} cm away"
        " from the payload in the horizontal plane."
    )
    return order


def request(goal, condition, seed, arm, partition):
    """Publish operator assembly setting separately from the private physics."""
    order = public_workorder(goal)
    order["instruction"] += f" Public assembly setting: {condition}."
    return workorder_request(
        WORKER_MODULE, order, slot=f"{seed}-{goal}-{arm}", seed=seed, condition=condition, partition=partition,
        q="closed_entry", u=arm, goal=goal, version=VERSION, max_steps=MAX_STEPS,
        timeout_s=TIMEOUT_S, sampling={"retainer_side_view": True},
    ).to_dict()


def schedule(partition, layouts, arms=ARMS):
    """Keep the same entrance and public target for every role in a cell."""
    return [request(goal, "retained", seed, arm, partition)
            for seed, goal, arm in product(layouts, GOALS, arms)]


_PUBLIC_ENTRY = '''
def target_requirements(report):
    order = report["task_context"].metadata["public_workorder"]
    return {"opening_m": {"min": order["targets"][0]["value"]},
            "clearance_m": {"min": order["targets"][1]["value"]}}


def target_direction(report):
    order = report["task_context"].metadata["public_workorder"]
    return order["successor"]["direction"]["from_vector"][1]


def public_assembly(report):
    order = report["task_context"].metadata["public_workorder"]
    label = order["instruction"].rsplit(" Public assembly setting: ", 1)
    if len(label) == 2 and label[1] in ("retained.", "returning."):
        return label[1][:-1]
    return None


def select_retainer_opening(report, goal):
    context = public_assembly(report)
    requirements = target_requirements(report)
    ordinary = "A"
    if context != "retained" or target_direction(report) < 0 or requirements["opening_m"]["min"] > .080:
        ordinary = "B"
    start = report["before_q"]
    decision = opening_selection(context, requirements, ordinary, report["cube_origin"] is not None)
    decision["context"] = context
    decision["decision_step"] = control_step(start)
    decision["public_fallback"] = ordinary
    if decision["action"] == "C":
        decision["action"] = ordinary
        decision["origin"] = "public_geometry"
    return decision


def target_opening_ready(report, candidate, ready):
    if not ready:
        return False
    observed = [row for row in report["policy_diagnostics"]["directional_readouts"]
                if row["id"] in ("opening_hold_" + candidate, "opening_hold_" + candidate + "_before_hold")
                and row["sampled_step"] == row["step"] and row["opening_m"] is not None
                and row["payload_m"] is not None]
    limits = target_requirements(report)
    return len(observed) >= 2 and all(
        row["opening_m"] >= limits["opening_m"]["min"]
        and math.dist(row["hand_m"][:2], row["payload_m"][:2]) >= limits["clearance_m"]["min"]
        for row in observed[-2:]
    )
'''


def source_for(arm, *, profile=source.PROFILE, asset=None):
    """Compile one frozen source decision into the same closed-loop execution module."""
    if arm == "C":
        decision = '''def opening_selection(context, requirements, ordinary, valid):
    return {"action": "C", "reason": "ordinary_public_feedback", "origin": "public_geometry"}
'''
    elif arm in ("A", "B"):
        decision = f'''def opening_selection(context, requirements, ordinary, valid):
    return {{"action": {arm!r}, "reason": "isolated_host_reference", "origin": "reference"}}
'''
    else:
        mechanism = "JOINT" if arm in ("DEC", "BAL", "ENT", "SRC") else arm
        decision = compile_selector(asset, mechanism) + f'''
def opening_selection(context, requirements, ordinary, valid):
    chosen = choose_source_action(context, requirements, {asset["scope"]!r}, valid=valid)
    chosen["origin"] = "source" if chosen["action"] != "C" else "public_geometry"
    return chosen
'''
    program = policy.source_for(
        "C", c_profile=policy.PUBLIC_FEEDBACK, control_profile=policy.SAME_VIEW_PREGRASP,
        selector_source=decision + _PUBLIC_ENTRY,
    )
    if profile != source.ARBITRATED_PROFILE:
        program = source.arbitrate_unload(program)
    program = program.replace("side = direction_signs.get(goal)", "side = target_direction(report)")
    program = program.replace(
        'report["policy_diagnostics"]["opening_hold"] = {"step": current["step"],',
        'ready = target_opening_ready(report, candidate, ready)\n'
        '    report["policy_diagnostics"]["opening_hold"] = {"step": current["step"],',
    )
    return source.apply_profile(program, profile)


def _evaluate(initial, final, result, *, goal):
    direction, threshold, clearance = GOALS[goal]
    score = scoring.evaluate(initial, final, result, goal=direction)
    continuous_opening_m = continuous_inspection_clearance_m = None
    if score["held_open_step"] is not None and score["lift_step"] is not None:
        first = score["held_open_step"] - policy.STABLE_STEPS
        last = score["lift_step"] + 1
        samples = final["directional_samples"]
        continuous_opening_m = min(row["minimum_travel_m"] for row in samples[first:last])
        continuous_inspection_clearance_m = min(
            math.hypot(*row["hand_from_payload_m"][:2]) for row in samples[first:score["held_open_step"] + 1]
        )
    if score["success"] and (continuous_opening_m is None or continuous_opening_m < threshold):
        score.update(success=False, failure_reason="requested_opening_not_held_through_lift")
    if score["success"] and (continuous_inspection_clearance_m is None or continuous_inspection_clearance_m < clearance):
        score.update(success=False, failure_reason="requested_inspection_clearance_not_held")
    return {**score, "scoring_version": SCORING_VERSION, "continuous_opening_m": continuous_opening_m,
            "continuous_inspection_clearance_m": continuous_inspection_clearance_m,
            "placement_error_m": math.hypot(*final["payload_pad_error_m"][:2]),
            "placement_speed_m_per_s": final["payload_speed_m_per_s"]}


def make_adapter(recorder, *, goal, public_workorder, **options):
    """Use the previously delivered plant with the current public combination."""
    direction = GOALS[goal][0]
    adapter = native.make_adapter(recorder, goal=direction, side_view=True, **options)
    adapter.public_workorder = public_workorder
    return adapter


def execute(assignment, destination):
    """Execute the full work order using the regular CaP recorder and robot API."""
    validate_workorder(assignment.workorder, public_workorder(assignment.goal))
    if assignment.version != VERSION or assignment.condition not in CONDITIONS:
        raise ValueError("Target assignment does not bind this public adapter")
    metadata = replace(TASK, task_name="retainer_directional", language=assignment.workorder["instruction"],
                       camera_names=(*TASK.camera_names, native.SIDE_VIEW))
    experiments.execute_episode(
        assignment, destination, task=metadata, adapter_factory=partial(make_adapter, seed=assignment.seed),
        save_public_entry=True, save_public_stages=("opening_window_begin", "opening_window_end",
            *native.UNLOAD_FRAME_PHASES, *native.GRASP_FRAME_PHASES), host_constraint_events=host_constraints,
        public_workorder=assignment.workorder, host_evaluate=partial(_evaluate, goal=assignment.goal),
        host_project=scoring.project,
    )


def score_receipt(run, pair, receipt):
    """Rebuild judgment and public event binding from archived native evidence."""
    native_score = pair["host_evaluation"]
    result = read(run / "source/program-result.json")["result"] or {}
    rebuilt = _evaluate(native_score["initial"], native_score["final"], result, goal=receipt["goal"])
    if rebuilt != native_score["score"] or rebuilt["steps"] != receipt["steps_executed"]:
        raise ValueError("Target assessment differs from the closed native result")
    projection = scoring.project(pair)
    projection["terminal"]["completed_success"] = receipt["task_success"]
    if projection != receipt["workorder_execution"] or projection != pair["workorder_execution"]:
        raise ValueError("Target public action binding changed")
    diagnostics = pair["public_policy_diagnostics"] or {}
    return {"native_score": rebuilt, "workorder_execution": projection, "scoring_version": SCORING_VERSION,
            "constraint": bool(rebuilt["process_violations"] or receipt["constraints"]),
            "first_selection": diagnostics.get("frozen_selection"), "recovery": diagnostics.get("fallback")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    execute(experiments.ExperimentRequest.from_dict(read(args.output_root / "request.json")), args.output_root)


if __name__ == "__main__":
    main()
