"""Current-library D1 work order and its host-only Panda reference worker."""

from __future__ import annotations

import argparse
import ast
from dataclasses import replace
from functools import partial
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

from cap_harness.robosuite.registry import RobosuiteTaskRegistry
from cap_harness.runtime import _ProgramValidator
from geoevo import (
    frozen_capability,
    retainer_directional_score,
    retainer_policy,
    retainer_task,
    workorder_events,
)
from geoevo import retainer_directional as directional
from geoevo.experiments import ExperimentRequest, execute_episode
from geoevo.m3_supplement import read
from geoevo.retainer_directional_policy import BOUNDED_RETAINED_RELEASE, LEFT, PUBLIC_FEEDBACK
from geoevo.retainer_directional_policy import source_for as directional_source
from geoevo.task_intake import workorder_request
from geoevo.workorder import bind_workorder, make_workorder

WORKER_MODULE = "geoevo.v3_batch10_d1"
VERSION = "retainer-pick-and-reclose-v1"
SCORING_VERSION = "retainer-pick-and-reclose-host-v1"
GOAL = "retainer_left_pick_and_reclose"
CONDITIONS = ("retained",)
MAX_STEPS, TIMEOUT_S = directional.MAX_STEPS, directional.TIMEOUT_S
PARTITION = "current-d1-reference"
LAYOUTS = (79501, 79502)
ROLES = ("R1", "R2")
SUPPLEMENT_ROLES = ("R3", "R4")
DEFAULT_LIBRARY = Path("outputs/v3-batch8/retainer-routes")
DEFAULT_EXCLUSIONS = Path("outputs/v3-batch9/layout-exclusions.json")
CLOSE_M = .008
CLOSE_TICKS = 5
CLOSE_SPEED_M_S = .012
PUBLIC_CLOSE_M = .012
MIN_REVERSE_TRAVEL_M = .045
REFERENCE_PLANS = {
    "R1": {"engage_offset": .054, "contact_dz": -.031, "stroke_offsets": (.013,), "stroke_steps": (86,)},
    "R2": {"engage_offset": .054, "contact_dz": -.022, "stroke_offsets": (.035, .008), "stroke_steps": (52, 64)},
}
SUPPLEMENT_PLANS = {
    "R3": {"engage_offset": .054, "contact_dz": -.022, "stroke_offsets": (.035, .008, -.030),
           "stroke_steps": (48, 56, 70)},
    "R4": {"engage_offset": .054, "contact_dz": -.022, "stroke_offsets": (.025, -.012, -.044),
           "stroke_steps": (52, 60, 64)},
}


def public_workorder(goal):
    if goal != GOAL:
        raise ValueError("Unknown current-library D1 work order")
    base = directional.public_workorder(LEFT)
    return make_workorder(
        WORKER_MODULE, GOAL, objects=base["objects"], reference=base["reference"],
        targets=[*base["targets"], {"metric": "final_empty_carrier_opening", "object": "carrier",
                                  "unit": "m", "bound": "max", "value": CLOSE_M}],
        limits=[*base["limits"], {"metric": "payload_undisturbed_after_release_clearance", "expected": True}],
        stability=base["stability"],
        successor={**base["successor"], "after_delivery": {"kind": "reclose_empty_carrier",
                   "stability_steps": CLOSE_TICKS, "maximum_speed_m_s": CLOSE_SPEED_M_S}},
        clearance=base["clearance"],
        instruction=(base["instruction"] + " After stable delivery and hand clearance, leave the cube undisturbed and push "
                     "the red tab toward its original position to close the empty carrier within 8 mm. "
                     "Withdraw the hand and verify that the carrier remains closed for five control steps."),
        source=VERSION,
    )


def schedule(layouts=LAYOUTS, partition=PARTITION, roles=ROLES):
    return [workorder_request(
        WORKER_MODULE, public_workorder(GOAL), slot=f"{seed}-reference-{role}", seed=seed,
        condition=CONDITIONS[0], partition=partition, q="closed_entry", u=role,
        sampling={"retainer_side_view": True},
    ).to_dict() for seed in layouts for role in roles]


def stage_decision(config, rows):
    layouts = {assignment["seed"] for assignment in config["requests"]}
    dispositions = {seed: [row["disposition"] for row in rows if row["assignment"]["seed"] == seed]
                    for seed in layouts}
    confirmed = {seed for seed, states in dispositions.items() if "compliant" in states}
    if confirmed == layouts:
        return "reference_passed"
    exhausted = {seed for seed, states in dispositions.items()
                 if states and all(state in ("failed", "violation") for state in states)}
    return "reference_gate_failed" if confirmed | exhausted == layouts else "pending"


def next_wave(config, rows, pending):
    eligible = []
    for assignment in pending:
        seed = assignment["seed"]
        if any(row["assignment"]["seed"] == seed and row["disposition"] in ("compliant", "inflight", "unresolved")
               for row in rows):
            continue
        if all(row["seed"] != seed for row in eligible):
            eligible.append(assignment)
    return eligible[:config["workers"]]


def _legacy_program():
    return directional_source("C", c_profile=PUBLIC_FEEDBACK, control_profile=BOUNDED_RETAINED_RELEASE)


_RECLOSE_PROGRAM = '''
direction_signs[reclose_goal] = 1
run_directional_delivery = run_policy


def read_reclose_tab(report, phase):
    obs = get_observation("agentview")
    frame = obs.cameras["agentview"]
    stamp = frame.timestamp_s
    tab = target_on(obs, 0)
    step = control_step(obs)
    sampled = None if stamp is None else round(stamp * 20)
    if sampled != step:
        tab = None
    origin = report["tab_origin"]
    if tab is not None and (abs(tab[1] - origin[1]) > .014 or abs(tab[2] - origin[2]) > .012):
        tab = None
    report["policy_diagnostics"].setdefault("reclose_reads", []).append({
        "phase": phase, "step": step, "sampled_step": sampled, "tab_m": tab,
        "opening_m": None if tab is None else tab[0] - origin[0],
    })
    report[phase] = obs
    return tab


def run_policy(report):
    if not run_directional_delivery(report):
        return False
    report["selected_u"] = reclose_role
    tab = read_reclose_tab(report, "before_reclose")
    origin = report["tab_origin"]
    if tab is None or not .040 <= tab[0] - origin[0] <= .105:
        return fail(report, "reclose_binding", "fresh_open_red_tab_unavailable")
    grip = close_gripper()
    if not grip.ok:
        return fail(report, "reclose_gripper", "gripper_close_failed")
    x, y, z = tab
    near = x + reclose_plan["engage_offset"]
    height = z + reclose_plan["contact_dz"]
    if waypoint(report, "reclose_stage", (near, y, z + .119), max_steps=52) is None:
        return False
    if waypoint(report, "reclose_engage", (near, y, height), max_steps=55) is None:
        return False
    for index, (offset, limit) in enumerate(zip(reclose_plan["stroke_offsets"], reclose_plan["stroke_steps"])):
        if waypoint(report, "reclose_push_" + str(index), (origin[0] + offset, y, height),
                    contact=True, max_steps=limit) is None:
            return False
    retreat = origin[0] + .057
    if waypoint(report, "reclose_retreat", (retreat, y, height), max_steps=38) is None:
        return False
    after = waypoint(report, "reclose_clear", (retreat, y, z + .125), max_steps=57)
    if after is None:
        return False
    joints = after.robot_state.joint_positions["primary"]
    for tick in range(reclose_ticks):
        if not move_to_joints(joints, max_steps=1).ok:
            return fail(report, "reclose_wait", "closed_window_execution_failed")
    closed_tab = read_reclose_tab(report, "after_reclose")
    if closed_tab is None or abs(closed_tab[0] - origin[0]) > reclose_public_limit:
        return fail(report, "reclose_verify", "closed_red_tab_unverified")
    return True
'''


def source_for(role):
    plan = (REFERENCE_PLANS | SUPPLEMENT_PLANS)[role]
    legacy = _legacy_program()
    if not legacy.endswith(retainer_policy._MAIN):
        raise ValueError("The frozen directional program lacks its standard public driver")
    bindings = (f"reclose_goal = {GOAL!r}\nreclose_role = {role!r}\nreclose_plan = {plan!r}\n"
                f"reclose_ticks = {CLOSE_TICKS}\nreclose_public_limit = {PUBLIC_CLOSE_M!r}")
    program = _RECLOSE_PROGRAM
    if role in SUPPLEMENT_PLANS:
        motion = program.index('    for index, (offset, limit)')
        hold = program.index('    joints = after.robot_state', motion)
        program = program[:motion] + '''    for index, (offset, limit) in enumerate(zip(reclose_plan["stroke_offsets"], reclose_plan["stroke_steps"])):
        pushed = waypoint(report, "reclose_push_" + str(index), (origin[0] + offset, y, height),
                          contact=True, max_steps=limit)
        if pushed is None:
            return False
        current = read_reclose_tab(report, "reclose_progress_" + str(index))
        if current is not None and abs(current[0] - origin[0]) <= .005:
            break
    hand = hand_xyz(pushed)
    after = waypoint(report, "reclose_clear", (hand[0], hand[1], z + .125), max_steps=57)
    if after is None:
        return False
''' + program[hold:]
    source = "\n".join((legacy.removesuffix(retainer_policy._MAIN), bindings, program, retainer_policy._MAIN))
    _ProgramValidator().visit(ast.parse(source))
    return source


def _reclose_native(final, placement):
    columns = final["contact_sample_columns"]
    rows = [dict(zip(columns, row, strict=True)) for row in final["contact_samples"]]
    directions = final["directional_samples"]
    if [row["step"] for row in rows] != list(range(1, len(directions))):
        raise ValueError("Reclosure requires one native contact row for every control tick")
    absent = {"stable_window": False, "delivery_clear_step": None, "reverse_step": None,
              "travel_m": None, "undisturbed": None}
    if placement is None:
        return absent
    pad_x = final["payload_world_m"][0] - final["payload_pad_error_m"][0]
    pad_y = final["payload_world_m"][1] - final["payload_pad_error_m"][1]

    def delivery_intact(row):
        return (row["pad_contact"] and not row["bilateral_grasp"] and not directions[row["step"]]["payload_contact"]
                and row["cube_speed_m_per_s"] <= .02 and
                max(abs(row["cube_x_m"] - pad_x), abs(row["cube_y_m"] - pad_y)) <= retainer_task.PLACEMENT_XY_TOLERANCE)

    clearance = next((row["step"] for row in rows[placement - 1:]
                      if row["hand_z_m"] >= retainer_task.CLEAR_HAND_Z and not row["carrier_contact"]
                      and delivery_intact(row)), None)
    if clearance is None:
        return absent
    tail = rows[clearance - 1:]
    window = tail[-CLOSE_TICKS:]
    travel = tail[-1]["carrier_m"]
    opening = tail[0]["carrier_m"]
    reverse = next((row["step"] for row in tail[1:] if row["tab_contact"]
                    and opening - row["carrier_m"] >= MIN_REVERSE_TRAVEL_M), None)
    undisturbed = all(delivery_intact(row) for row in tail)
    stable = (len(window) == CLOSE_TICKS and reverse is not None and reverse < window[0]["step"]
              and all(max(abs(row["carrier_m"]), abs(directions[row["step"]]["minimum_travel_m"])) <= CLOSE_M
                      and abs(row["carrier_velocity_m_per_s"]) <= CLOSE_SPEED_M_S
                      and not row["carrier_contact"] and row["hand_z_m"] >= retainer_task.CLEAR_HAND_Z
                      for row in window))
    return {"stable_window": stable, "delivery_clear_step": clearance, "reverse_step": reverse,
            "travel_m": travel, "undisturbed": undisturbed}


def evaluate(initial, final, result):
    directional_score = retainer_directional_score.evaluate(initial, final, result, goal=LEFT)
    closure = _reclose_native(final, directional_score["place_step"])
    violations = list(directional_score["process_violations"])
    if closure["undisturbed"] is False:
        violations.append("payload_disturbed_after_stable_delivery")
    reason = "process_violation" if violations else directional_score["failure_reason"]
    if reason is None and not closure["stable_window"]:
        reason = "empty_carrier_reclosure_incomplete"
    return {"scoring_version": SCORING_VERSION, "success": reason is None, "failure_reason": reason,
            "directional_score": directional_score, "reclosure": closure, "process_violations": violations}


def project(pair):
    native = pair["host_evaluation"]["score"]
    prior = native["directional_score"]
    base = retainer_directional_score.project({**pair, "host_evaluation": {"score": prior}})
    reads = {}
    diagnostics = pair.get("public_policy_diagnostics") or {}
    for row in diagnostics.get("reclose_reads", []):
        phase = row["phase"]
        valid = row["tab_m"] is not None and row["sampled_step"] == row["step"]
        reads[phase] = workorder_events.observation(
            phase, phase=phase, source="agentview_rgbd", frame="robot0_base", units={"opening": "m"},
            sampled_step=row["sampled_step"], available_step=row["step"], valid=valid,
            values={"opening": row["opening_m"], "tab_m": row["tab_m"]},
            error=None if valid else "red_tab_unavailable", validity_domain="same-session red tab and closed origin",
        )
    if first := reads.get("before_reclose"):
        command = next((row for row in diagnostics["waypoints"] if row["phase"] == "reclose_push_0"), None)
        step = round(command["end_s"] * 20) - command["steps"] + 1 if command and command["steps"] else None
        base["decisions"].append(workorder_events.decision(
            "reclose_empty_carrier", reading=first, decision_step=first["available_step"],
            commitment_step=step - 1 if step is not None else None, actual_action_index=step,
            execution_ok=(command is not None and (command["reason"] is None or "after_reclose" in reads)),
        ))
    base["observations"].extend(reads.values())
    base["terminal"] = workorder_events.terminal(
        predecessor_met=prior["predecessor_met"], successor_required=True,
        successor_success=bool(prior["successor_success"] and native["reclosure"]["stable_window"]),
        process_violations=list(dict.fromkeys([*native["process_violations"], *pair["constraints"]])),
        final_clear=prior["final_clear"],
    )
    return base


def score_receipt(run, pair, receipt):
    result = read(run / "source/program-result.json").get("result") or {}
    host = pair["host_evaluation"]
    rebuilt = evaluate(host["initial"], host["final"], result)
    execution = project(pair)
    execution["terminal"]["completed_success"] = receipt["task_success"]
    commands = [json.loads(line) for line in (run / "episode/steps.jsonl").read_text().splitlines()]
    if (rebuilt != host["score"] or rebuilt["success"] != host["endpoint_success"]
            or rebuilt["directional_score"]["steps"] != receipt["steps_executed"]
            or [row["step_index"] for row in commands] != list(range(1, receipt["steps_executed"] + 1))
            or receipt["workorder"] != pair["public_task_context"]["metadata"]["public_workorder"]
            or execution != pair["workorder_execution"] or execution != receipt["workorder_execution"]):
        raise ValueError("Current-library D1 score or execution differs from the original native receipt")
    spans = set()
    with (run / "trace/events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("category") == "program" and row.get("name") == "move_to_joints" and row["event"] == "span_start":
                spans.add(round(row["simulator_time_s"] * 20) + 1)
    if any(row["actual_action_index"] not in spans for row in execution["decisions"]
           if row["actual_action_index"] is not None):
        raise ValueError("A D1 decision lacks its actual public movement command")
    return {"native_score": rebuilt, "workorder_execution": execution, "scoring_version": SCORING_VERSION,
            "constraint": bool(rebuilt["process_violations"] or receipt["constraints"])}


def _metadata(order):
    return replace(retainer_task.TASK, task_name="retainer_directional", language=order["instruction"])


def _adapter(recorder, *, goal, public_workorder, **kwargs):
    if goal != GOAL:
        raise ValueError("Wrong work order for the reclosure worker")
    adapter = directional.make_adapter(recorder, goal=LEFT, public_workorder=directional.public_workorder(LEFT), **kwargs)
    adapter.public_workorder = public_workorder
    adapter.registry = RobosuiteTaskRegistry((_metadata(public_workorder),))
    return adapter


def execute(request, output, *, prepare_program=None):
    if request.version != VERSION or request.workorder is None or request.condition not in CONDITIONS:
        raise ValueError("The reclosure worker requires its versioned work order and retained condition")
    order = bind_workorder(WORKER_MODULE, request.goal, request.workorder)
    side_view = (request.sampling or {}).get("retainer_side_view") is True
    if not side_view:
        raise ValueError("The reclosure reference requires the same two views as the proven directional route")
    task = replace(_metadata(order), camera_names=(*retainer_task.TASK.camera_names, directional.SIDE_VIEW))
    execute_episode(request, output, task=task, adapter_factory=partial(_adapter, seed=request.seed, side_view=side_view),
                    public_workorder=order, save_public_entry=True,
                    save_public_stages=("before_reclose", "after_reclose"),
                    host_constraint_events=retainer_task.host_constraints, host_evaluate=evaluate,
                    host_project=project, prepare_program=prepare_program)


def preflight(library=DEFAULT_LIBRARY, exclusions=DEFAULT_EXCLUSIONS, *, layouts=LAYOUTS, supplement=False):
    """Establish the current route gap, known physical prefix and new public primitive feasibility."""
    excluded = read(exclusions)
    forbidden = set(excluded["future_batches_exclude"]).union(
        *(range(start, end + 1) for start, end in excluded["batch_partition_intervals"].values()))
    if forbidden.intersection(layouts):
        raise ValueError("Current D1 reference layouts overlap prior or sealed work")
    prefix = frozen_capability.lookup("retainer", LEFT, directional.VERSION, version_root=library, condition="retained")
    loaded = frozen_capability.load(prefix, version_root=library)
    if loaded.source != _legacy_program():
        raise ValueError("The checked directional prerequisite differs from the frozen current library")
    try:
        frozen_capability.lookup("retainer", GOAL, VERSION, version_root=library, condition="retained")
    except frozen_capability.CapabilityError as exc:
        if "incompatible goal" not in str(exc) and "incompatible api" not in str(exc):
            raise
    else:
        raise ValueError("The current library already has a complete reclosure route")

    geometry = {}
    pose = _joint_probe()
    evidence = [read(Path(name)) for name in loaded.evidence if name.endswith("receipt.json")]
    prefix_steps = max(row["steps_executed"] for row in evidence)
    plans = SUPPLEMENT_PLANS if supplement else REFERENCE_PLANS
    for seed in layouts:
        (x, y), _ = retainer_task.layout(seed)
        # Guard over the full 98 mm rail travel, using the Panda base transform and red tab design.
        x, y, z = x + .554 + .017, y - .061, -.009
        positions = [(x + .098 + .054, y, z + .119), (x + .098 + .054, y, z - .031),
                     (x + .035, y, z - .022), (x + .013, y, z - .031), (x + .008, y, z - .022),
                     (x + .057, y, z - .031), (x + .057, y, z + .125)]
        if supplement:
            positions = [(x + .098 + .054, y, z + .119), (x + .098 + .054, y, z - .022)]
            for plan in plans.values():
                for offset in plan["stroke_offsets"]:
                    positions.extend(((x + offset, y, z + plan["contact_dz"]), (x + offset, y, z + .125)))
        geometry[seed] = min(pose(*position) for position in positions)
    retreat_steps = 0 if supplement else 38
    added_caps = {role: 30 + 52 + 55 + sum(plan["stroke_steps"]) + retreat_steps + 57 + CLOSE_TICKS
                  for role, plan in plans.items()}
    if min(geometry.values()) <= 0 or any(prefix_steps + extra > MAX_STEPS for extra in added_caps.values()):
        raise ValueError("The public reference path has no known Panda joint or control-step headroom")
    for role in plans:
        source_for(role)
    return {"current_library": str(library), "complete_route_available": False, "workorder": public_workorder(GOAL),
            "proven_prefix": {"version": prefix.version, "receipts": list(loaded.evidence),
                              "maximum_observed_control_steps": prefix_steps},
            "missing_control": "After a stable left-side delivery, bind the red tab, push it from +X towards the "
                               "closed origin, clear the empty carrier and verify that it remains closed.",
            "public_primitive_plan": list(prefix.required_tools), "new_path_joint_margin_rad": geometry,
            "new_path_control_step_caps": added_caps, "registered_reference_requests": schedule(
                layouts, "current-d1-reference-supplement" if supplement else PARTITION, plans),
            "reference_admission": "credible_public_plan", "independent_native_references": "pending"}


def _joint_probe():
    xml = Path("third_party/robosuite/robosuite/models/assets/robots/panda/robot.xml")
    model = ET.parse(xml)
    bounds = [tuple(map(float, joint.get("range").split())) for joint in model.findall(".//joint")
              if joint.get("name", "").startswith("joint")]
    namespace = {"math": math}
    exec(retainer_policy._PANDA_JOINT_SOURCE, namespace)
    pose = namespace["pose_joints"]

    def joint_margin(x, y, z):
        return min(min(joint - lower, upper - joint)
                   for joint, (lower, upper) in zip(pose(x, y, z), bounds, strict=True))

    return joint_margin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--worker", action="store_true")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    if args.worker:
        if args.output_root is None:
            parser.error("--worker needs the registered case directory")
        execute(ExperimentRequest.from_dict(read(args.output_root / "request.json")), args.output_root)
    else:
        print(json.dumps(preflight(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
