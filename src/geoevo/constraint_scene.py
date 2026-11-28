"""Run a physical pilot with visually indistinguishable diagonal slide constraints."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import time

from cap_harness.artifacts import atomic_json
from cap_harness.robosuite.registry import RobosuiteTaskMetadata, RobosuiteTaskRegistry
from geoevo.experiments import ExperimentRequest, collect_pairs, execute_episode
from geoevo.r0 import LIFT, STROKE
from geoevo.slider_program import ENTRY

CAMERA = "agentview"
CAMERA_SIZE = 128
TASK = RobosuiteTaskMetadata(
    task_name="diagonal_slider_open_and_clear",
    environment="DiagonalSliderOpenAndClear",
    language="Push the red slider open along its rail, then lift the hand clear of it.",
    robots=("Panda",),
    camera_names=(CAMERA,),
    family="geoevo_mechanism",
)
WORKER_MODULE = "geoevo.constraint_scene"
REGISTRATION = Path(__file__).resolve().parents[2] / "configs/geoevo/batch2-scene.json"
CONDITIONS = ("negative", "positive")
QS = ("empty", "nudge")
US = ("follow_negative", "follow_positive", "feedback")
POLICY_VERSION = "diagonal-slider-e0-v2"
_STROKE_PARAMETERS = {
    "diagonal-slider-e0-v1": (0.093, 0.085, 0.098, 7),
    POLICY_VERSION: (0.115, 0.095, 0.113, 8),
}

_GEOMETRY_OFFSETS_M = {
    11: (0.0, 0.0),
    12: (0.0, 0.0),
    21: (0.004, -0.004),
    22: (-0.004, 0.004),
    31: (0.003, 0.005),
    32: (-0.003, -0.005),
    41: (0.005, 0.002),
    42: (-0.005, -0.002),
    51: (0.002, -0.005),
    52: (-0.002, 0.005),
    61: (0.005, -0.001),
    62: (-0.005, 0.001),
}


def geometry_offset(seed: int) -> tuple[float, float]:
    """Map registered seed identities to common physical fixture translations."""
    return _GEOMETRY_OFFSETS_M[seed]


def make_adapter(
    recorder,
    *,
    max_steps: int,
    condition: str,
    goal: str,
    seed: int,
    invalid_sensor: bool = False,
):
    """Construct the host-only slide axis and endpoint scorer."""
    from robosuite.controllers import load_controller_config

    from geoevo.robosuite_bridge import (
        RobosuiteAdapter,
        SliderInvalidDepthAdapter,
        SliderOpenAndClear,
    )

    if condition not in CONDITIONS or goal != "open_clear":
        raise ValueError(f"unknown diagonal fixture assignment {(condition, goal)}")
    offset_x, offset_y = geometry_offset(seed)
    axis = "1 1 0" if condition == "positive" else "1 -1 0"

    class DiagonalSliderOpenAndClear(SliderOpenAndClear):
        def _load_model(self):
            super()._load_model()
            body = self.slider.get_obj()
            body.find("joint").set("axis", axis)
            body.set("pos", f"{0.02 + offset_x} {offset_y} 0.88")

        def _reset_internal(self):
            super()._reset_internal()
            self.contact_steps = 0
            self.first_contact_step = None

        def _post_action(self, action):
            if self.check_contact(self.robots[0].gripper, self.slider):
                self.contact_steps += 1
                if self.first_contact_step is None:
                    self.first_contact_step = self.timestep
            return super()._post_action(action)

        def endpoint(self):
            scores = super().endpoint()
            scores.update(
                gripper_contact_steps=self.contact_steps,
                first_gripper_contact_step=self.first_contact_step,
                slider_start_world_xy_m=(0.02 + offset_x, offset_y),
                successor_complete=scores["hand_clear"],
            )
            return scores

        def _check_success(self):
            return self.contact_steps > 0 and super()._check_success()

    def make_env(task):
        return DiagonalSliderOpenAndClear(
            condition="m1",
            goal=goal,
            robots=task.robots,
            controller_configs=load_controller_config(default_controller="JOINT_POSITION"),
            initialization_noise=None,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=task.camera_names,
            camera_heights=CAMERA_SIZE,
            camera_widths=CAMERA_SIZE,
            camera_depths=True,
            horizon=max_steps,
            hard_reset=False,
        )

    adapter = SliderInvalidDepthAdapter if invalid_sensor else RobosuiteAdapter
    return adapter(
        registry=RobosuiteTaskRegistry((TASK,)),
        env_factory=make_env,
        run_observer=recorder,
        camera_height=CAMERA_SIZE,
        camera_width=CAMERA_SIZE,
        horizon=max_steps,
    )


_PUBLIC_CONTROL = """
import math


def slider_top(observation):
    camera = observation.cameras["agentview"]
    rgb, depth = camera.rgb, camera.depth_m
    red = (rgb[:, :, 0] > 1.5 * rgb[:, :, 1]) & (rgb[:, :, 0] > 1.5 * rgb[:, :, 2])
    rows, columns = (red & (depth > 0)).nonzero()
    z = depth[rows, columns]
    k = camera.intrinsics
    x = (columns - k[0, 2]) * z / k[0, 0]
    y = (rows - k[1, 2]) * z / k[1, 1]
    t = camera.camera_pose.as_matrix()
    base_z = t[2, 0] * x + t[2, 1] * y + t[2, 2] * z + t[2, 3]
    top = (base_z >= 0.035) & (base_z <= 0.055)
    if len(top.nonzero()[0]) < 8:
        return None
    base_x = t[0, 0] * x + t[0, 1] * y + t[0, 2] * z + t[0, 3]
    base_y = t[1, 0] * x + t[1, 1] * y + t[1, 2] * z + t[1, 3]
    xs, ys = sorted(base_x[top].tolist()), sorted(base_y[top].tolist())
    edge = xs[int(0.90 * (len(xs) - 1))]
    y_mid = (ys[int(0.05 * (len(ys) - 1))] + ys[int(0.95 * (len(ys) - 1))]) / 2
    return (edge - 0.022, y_mid, float(z[top][0] / k[1, 1]))


def hand_xy(observation):
    position = observation.robot_state.end_effector_poses["primary"].position
    return (float(position[0]), float(position[1]))


def joints_for_xy(table, x, y):
    # The base yaw maps the calibrated radial targets to a horizontal XY target.
    radius = min(table[-1][0], max(table[0][0], math.hypot(x, y)))
    yaw = math.atan2(y, x)
    for left, right in zip(table[:-1], table[1:]):
        if radius <= right[0]:
            fraction = (radius - left[0]) / (right[0] - left[0])
            a, b, c = [start + (end - start) * fraction for start, end in zip(left[1], right[1])]
            return (yaw, a, 0.0, b, 0.0, c, 0.785398 + yaw)


def checked(report, phase, motion, contact=False):
    if motion.ok:
        return True
    if (
        contact and motion.final_observation is not None
        and not (motion.terminated or motion.truncated)
        and motion.error.details.get("reason") == "joint_convergence_timeout"
    ):
        report["policy_diagnostics"]["tracking_residuals"].append(
            [phase, motion.steps_executed, float(motion.error.details["joint_error_rad"])]
        )
        return True
    report["failed_phase"] = phase
    report["motion_error"] = str(motion.error)
    return False


def planar(report, phase, x, y, *, contact=False, clear=False):
    target = joints_for_xy(lift_table if clear else stroke_table, x, y)
    motion = move_to_joints(target, tolerance=0.026 if contact else 0.015,
                            max_steps=44 if contact else 65)
    return checked(report, phase, motion, contact=contact)


def approach(report, phase, center, observation):
    x, y = center[0] - 0.062, center[1]
    hand = hand_xy(observation)
    if abs(hand[0] - x) < 0.012 and abs(hand[1] - y) < 0.010:
        return True
    return planar(report, phase, x, y)


def trial(report, origin, observation):
    if selected_q == "empty":
        return True
    return approach(report, "q_approach", origin, observation) and planar(
        report, "q_contact", origin[0] - 0.005, origin[1], contact=True
    )


def fixed_stroke(report, origin, position, observation, sign):
    if not approach(report, "u_approach", position, observation):
        return False
    progress = (position[0] - origin[0]) * math.sqrt(2)
    for travel in (0.029, 0.058, directional_travel):
        if travel < progress + 0.008:
            continue
        x = position[0] - 0.039 + (travel - progress) / math.sqrt(2)
        y = position[1] + sign * (travel - progress) / math.sqrt(2)
        if not planar(report, "u_directional", x, y, contact=True):
            return False
    return True


def feedback_stroke(report, origin, position, observation):
    if not approach(report, "u_approach", position, observation):
        return False
    direction = None
    for attempt in range(feedback_attempts):
        dx, dy = position[0] - origin[0], position[1] - origin[1]
        progress = math.hypot(dx, dy)
        if progress >= feedback_stop:
            return True
        if dx >= 0.008 and abs(dy) >= 0.008:
            slope = min(1.45, max(-1.45, dy / dx))
            scale = math.hypot(1.0, slope)
            direction = (1 / scale, slope / scale)
        hand = hand_xy(observation)
        if direction is None:
            x, y = max(position[0] - 0.022, hand[0] + 0.018), origin[1]
        else:
            step_length = min(0.040, max(0.018, feedback_target - progress))
            x = position[0] - 0.040 + step_length * direction[0]
            y = position[1] + step_length * direction[1]
        report["policy_diagnostics"]["feedback_targets"].append(
            [attempt, position[:2], hand, direction, (x, y)]
        )
        if not planar(report, "u_feedback", x, y, contact=True):
            return False
        observation = get_observation("agentview")
        observed = slider_top(observation)
        if observed is not None:
            position = observed
    return True


def run_pair(report):
    if not checked(report, "close_gripper", close_gripper()) or not checked(
        report, "prefix", move_to_joints(entry, tolerance=0.015, max_steps=85)
    ):
        return
    before = get_observation("agentview")
    report["before_q"] = before
    origin = slider_top(before)
    if origin is None:
        report["failed_phase"] = "q_binding"
        report["motion_error"] = "invalid_public_depth"
        return
    report["q_started"] = True
    q_ok = trial(report, origin, before)
    after = get_observation("agentview")
    report["after_q"] = after
    position = slider_top(after)
    report["readout_resolution_m"] = origin[2]
    report["response"] = None if position is None else position[1] - origin[1]
    report["policy_diagnostics"]["before_q_center_m"] = origin[:2]
    report["policy_diagnostics"]["after_q_center_m"] = None if position is None else position[:2]
    if not q_ok:
        return
    if position is None:
        report["failed_phase"] = "u_binding"
        report["motion_error"] = "invalid_public_depth"
        return
    u = selected_u
    if route is not None:
        threshold, left, right = route
        u = left if report["response"] <= threshold else right
    report["selected_u"] = u
    report["u_started"] = True
    if u == "feedback":
        stroke_ok = feedback_stroke(report, origin, position, after)
    else:
        sign = 1 if u == "follow_positive" else -1
        stroke_ok = fixed_stroke(report, origin, position, after, sign)
    if stroke_ok:
        report["after_stroke"] = get_observation("agentview")
        hand = hand_xy(report["after_stroke"])
        planar(report, "u_lift", hand[0], hand[1], clear=True)
    report["after_u"] = get_observation("agentview")


result = {
    "task_context": get_task_context(),
    "q_started": False,
    "u_started": False,
    "policy_diagnostics": {"feedback_targets": [], "tracking_residuals": []},
}
run_pair(result)
"""


def program_source(
    q: str,
    u: str,
    *,
    route: tuple[float, str, str] | None = None,
    version: str = POLICY_VERSION,
) -> str:
    """Compile one policy from public inputs, optionally routing on signed Q response."""
    if q not in QS or u not in US:
        raise ValueError(f"unknown diagonal fixture pair {(q, u)}")
    if route is not None and (q == "empty" or any(branch not in US for branch in route[1:])):
        raise ValueError(f"invalid public response route {route}")
    parameters = _STROKE_PARAMETERS[version]
    constants = (
        f"selected_q = {q!r}\nselected_u = {u!r}\nroute = {route!r}\n"
        f"entry = {ENTRY!r}\nstroke_table = {STROKE!r}\nlift_table = {LIFT!r}\n"
        f"directional_travel, feedback_stop, feedback_target, feedback_attempts = {parameters!r}\n"
    )
    return constants + _PUBLIC_CONTROL


def run_development(wave: int, root: Path | None = None) -> Path:
    """Execute one fixed development schedule and retain all registered outcomes."""
    config = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    stage = config["development"][str(wave)]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = (root or Path(config["output_root"])) / f"development-{wave}-{stamp}"
    items = [
        (
            ExperimentRequest(
                slot=f"{seed:02d}-{condition}-{q}-{u}",
                seed=seed,
                partition="batch2-development",
                condition=condition,
                goal="open_clear",
                q=q,
                u=u,
                version=stage["version"],
                max_steps=stage["max_steps"],
                timeout_s=stage["timeout_s"],
                sampling={"strategy": "fixed_development_slots", "p_q": None, "p_u": None},
            ),
            program_source(q, u, version=stage["version"]),
        )
        for seed, condition, q, u in stage["slots"]
    ]
    if len(items) != stage["denominator"]:
        raise ValueError("registered development denominator does not match its schedule")
    output.mkdir(parents=True)
    atomic_json(output / "registration.json", config)
    atomic_json(output / "schedule.json", [asdict(request) for request, _ in items])
    print(f"registered {len(items)} development requests at {output}", flush=True)
    started = time.monotonic()
    receipts = collect_pairs(items, output, workers=stage["workers"], worker_module=WORKER_MODULE)
    atomic_json(
        output / "summary.json",
        {
            "denominator": len(items),
            "wave": wave,
            "wall_s": time.monotonic() - started,
            "worker_wall_s": sum(receipt["wall_s"] for receipt in receipts),
            "total_steps": sum(receipt["steps_executed"] or 0 for receipt in receipts),
            "model_calls": 0,
            "receipts": receipts,
        },
    )
    print(f"development summary: {output / 'summary.json'}", flush=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--development-wave", type=int)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        request = ExperimentRequest(**json.loads((args.output_root / "request.json").read_text()))
        execute_episode(
            request,
            args.output_root,
            task=TASK,
            adapter_factory=partial(make_adapter, seed=request.seed),
            save_public_entry=True,
        )
    elif args.development_wave is not None:
        run_development(args.development_wave, args.output_root)
    else:
        parser.error("provide --development-wave")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
