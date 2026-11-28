"""Run the M3 Robosuite slider and spring-button admission task."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
import json
import os
from pathlib import Path
import random
from shutil import copyfile
import time

from cap_harness.artifacts import atomic_json
from cap_harness.robosuite.registry import RobosuiteTaskMetadata, RobosuiteTaskRegistry
from geoevo.experiments import ExperimentRequest, collect_pairs, execute_episode
from geoevo.m3_task_policy import (
    INITIAL_QS,
    INITIAL_US,
    PUBLIC_API,
    SHARED_FREE_SOURCE,
    SHARED_Q,
    SHARED_U,
    compile_free,
    compile_pair,
    compile_route,
    hand_upper_source,
    public_helpers,
)

__all__ = [
    "CONDITION",
    "CONDITIONS",
    "GOAL",
    "INITIAL_QS",
    "INITIAL_US",
    "MAX_STEPS",
    "PUBLIC_API",
    "SHARED_FREE_SOURCE",
    "SHARED_Q",
    "SHARED_U",
    "TASK",
    "TIMEOUT_S",
    "WORKER_MODULE",
    "compile_free",
    "compile_pair",
    "compile_route",
    "hand_upper_source",
    "public_helpers",
]

WORKER_MODULE = "geoevo.m3_task"
GOAL = "open_press"
VERSION = "slider-spring-button-v6"
CONDITIONS = ("button-low", "button-high")
CONDITION = CONDITIONS[0]
MAX_STEPS = 500
TIMEOUT_S = 150
PRESS_TRAVEL_M = 0.009
CAMERA = "agentview"
BUTTON_CAMERA = "buttonview"
BUTTON_SIDE_VIEW = {
    "name": "buttonside", "pos": "0.02 -0.175 0.822",
    "quat": "0.7071067811865476 0.7071067811865476 0 0", "fovy": "26",
}
TASK = RobosuiteTaskMetadata(
    task_name="slider_reveal_and_press_button",
    environment="SliderRevealAndPressButton",
    language="Open the red slider, press the revealed blue button fully, then lift clear.",
    robots=("Panda",),
    camera_names=(CAMERA, BUTTON_CAMERA),
    family="geoevo_mechanism",
)
REGISTRATION = Path("configs/geoevo/m3-task.json")


def button_position(seed: int) -> tuple[float, float, float]:
    """Deterministically assign real geometric variation to reset seeds."""
    variation = random.Random(seed)
    x = 0.020 + variation.uniform(-0.004, 0.004)
    y = variation.uniform(0.006, 0.013)
    if 21 <= seed % 100 <= 24 or seed in {713, 714}:
        y = -y
    return x, y, 0.834 + variation.uniform(-0.001, 0.001)


def make_adapter(recorder, *, max_steps, condition, goal, seed, invalid_sensor=False, side_camera=False):
    """Build the same Panda/slider model with a separate physical successor."""
    from robosuite.controllers import load_controller_config
    from robosuite.models.objects import BoxObject
    from robosuite.utils.mjcf_utils import new_element

    from cap_harness.contracts import Observation
    from geoevo.robosuite_bridge import (
        CAMERA_SIZE,
        OPEN_TRAVEL_M,
        RobosuiteAdapter,
        SliderInvalidDepthAdapter,
        SliderOpenAndClear,
    )

    if condition not in CONDITIONS or goal != GOAL:
        raise ValueError(f"unknown M3 assignment {(condition, goal)}")
    stiffness = {"button-low": 90, "button-high": 1600}[condition]
    button_x, button_y, button_top = button_position(seed)

    class SliderRevealAndPressButton(SliderOpenAndClear):
        def _load_model(self):
            super()._load_model()
            slider_body = self.slider.get_obj()
            # Retain the public top height and push face, and provide room
            # underneath the closed slider for the button's separate body.
            slider_body.set("pos", "0.02 0 0.90")
            for geom in slider_body.findall("geom"):
                geom.set("size", "0.025 0.035 0.055")
            self.button = BoxObject(
                name="blue_button",
                size=[0.014, 0.014, 0.005],
                rgba=[0.04, 0.11, 0.95, 1.0],
                joints=[
                    {
                        "type": "slide",
                        "axis": "0 0 -1",
                        "limited": "true",
                        "range": "0 0.015",
                        "damping": "0.8",
                        "stiffness": str(stiffness),
                    }
                ],
            )
            self.button.get_obj().set("pos", f"{button_x} {button_y} {button_top - 0.005}")
            self.model.merge_objects([self.button])
            self.model.mujoco_objects.append(self.button)
            # The wrist obscures the revealed cap in the overhead camera.
            # A public view from the table edge sees below that occlusion.
            self.model.worldbody.append(
                new_element(
                    "camera",
                    name=BUTTON_CAMERA,
                    pos="0.02 -0.48 1.27",
                    quat="0.913 0.407 0 0",
                )
            )
            if side_camera:
                self.model.worldbody.append(new_element("camera", **BUTTON_SIDE_VIEW))

        def _reset_internal(self):
            super()._reset_internal()
            self.first_open_step = None
            self.first_button_contact_step = None
            self.first_press_step = None
            self.press_peak_while_open = 0.0
            self.button_contact_steps = 0
            self.slider_contact_steps = 0

        def _post_action(self, action):
            slide = float(self.sim.data.get_joint_qpos(self.slider.joints[0]))
            if self.check_contact(self.robots[0].gripper, self.slider):
                self.slider_contact_steps += 1
            if slide >= OPEN_TRAVEL_M and self.first_open_step is None:
                self.first_open_step = self.timestep
            if self.check_contact(self.robots[0].gripper, self.button):
                self.button_contact_steps += 1
                if self.first_button_contact_step is None:
                    self.first_button_contact_step = self.timestep
                if slide >= OPEN_TRAVEL_M and self.timestep > self.first_open_step:
                    travel = float(self.sim.data.get_joint_qpos(self.button.joints[0]))
                    self.press_peak_while_open = max(self.press_peak_while_open, travel)
                    if travel >= PRESS_TRAVEL_M and self.first_press_step is None:
                        self.first_press_step = self.timestep
            return super()._post_action(action)

        def endpoint(self):
            result = super().endpoint()
            button_touching = self.check_contact(self.robots[0].gripper, self.button)
            result.update(
                hand_clear=result["hand_clear"] and not button_touching,
                button_contact=button_touching,
                button_travel_m=float(self.sim.data.get_joint_qpos(self.button.joints[0])),
                button_peak_travel_after_open_m=self.press_peak_while_open,
                button_required_travel_m=PRESS_TRAVEL_M,
                first_open_step=self.first_open_step,
                first_button_contact_step=self.first_button_contact_step,
                first_press_after_open_step=self.first_press_step,
                slider_contact_steps=self.slider_contact_steps,
                button_contact_steps=self.button_contact_steps,
                successor_complete=(
                    self.first_press_step is not None and result["hand_clear"] and not button_touching
                ),
            )
            return result

        def _check_success(self):
            result = self.endpoint()
            return (
                result["slider_open"]
                and result["slider_contact_steps"] > 0
                and result["successor_complete"]
            )

    def make_env(task):
        return SliderRevealAndPressButton(
            condition="m1",
            goal="open_clear",
            robots=task.robots,
            controller_configs=load_controller_config(default_controller="JOINT_POSITION"),
            initialization_noise=None,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=tuple(name for name in task.camera_names if name != BUTTON_SIDE_VIEW["name"]),
            camera_heights=CAMERA_SIZE,
            camera_widths=CAMERA_SIZE,
            camera_depths=True,
            horizon=max_steps,
            hard_reset=False,
        )

    class ButtonSideAdapter(RobosuiteAdapter):
        """Sample the extra view on explicit observations, outside the control step."""

        _during_step = False

        def native_step(self, action):
            self._during_step = True
            try:
                return super().native_step(action)
            finally:
                self._during_step = False

        def get_observation(self):
            if not self._during_step:
                return super().get_observation()
            return Observation(
                cameras={name: self._camera_observation(name) for name in (CAMERA, BUTTON_CAMERA)},
                robot_state=self.get_robot_state(), task_context=self.get_task_context(),
                timestamp_s=self.current_time_s,
            )

        def _camera_observation(self, name):
            key = f"{name}_image"
            if name == BUTTON_SIDE_VIEW["name"] and key not in self._raw_observation:
                sim = self._require_env().sim
                rgb, depth = sim.render(camera_name=name, width=CAMERA_SIZE, height=CAMERA_SIZE, depth=True)
                self._raw_observation[key] = rgb
                self._raw_observation[f"{name}_depth"] = depth
            return super()._camera_observation(name)

    adapter = ButtonSideAdapter if side_camera else SliderInvalidDepthAdapter if invalid_sensor else RobosuiteAdapter
    return adapter(
        registry=RobosuiteTaskRegistry((TASK,)),
        env_factory=make_env,
        run_observer=recorder,
        camera_height=CAMERA_SIZE,
        camera_width=CAMERA_SIZE,
        horizon=max_steps,
    )


def _stage(stage_id: str, output: Path | None) -> None:
    config = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    stage = config["stages"][stage_id]
    if stage["version"] != VERSION:
        raise ValueError(f"stage {stage_id} belongs to the archived {stage['version']} source")
    output = output or Path(stage["output_root"])
    os.environ.pop("EGL_PLATFORM", None)
    os.environ.update(config["backend_environment"])
    sources = {
        "feedback": compile_pair(SHARED_Q, SHARED_U, q_name="empty", u_name="feedback"),
        "hand-upper": hand_upper_source(),
    }
    items = [
        (
            ExperimentRequest(
                slot=f"{seed}-{condition}-{name}",
                seed=seed,
                partition=f"m3-admission-{stage_id}",
                condition=condition,
                goal=GOAL,
                q="empty",
                u=name,
                version=VERSION,
                max_steps=MAX_STEPS,
                timeout_s=TIMEOUT_S,
                sampling={"strategy": "registered_fixed", "p_q": None, "p_u": None},
            ),
            sources[name],
        )
        for seed, condition, name in stage["slots"]
    ]
    if len(items) != stage["denominator"]:
        raise ValueError("registered denominator does not match the slot list")
    output.mkdir(parents=True)
    atomic_json(output / "registration.json", config)
    atomic_json(output / "schedule.json", [asdict(slot) for slot, _ in items])
    frozen = output / "frozen-source"
    frozen.mkdir()
    for name in ("m3_task.py", "m3_task_policy.py"):
        copyfile(Path(__file__).with_name(name), frozen / name)
    for name, source in sources.items():
        (frozen / f"{name}.py").write_text(source, encoding="utf-8")
    started = time.monotonic()
    receipts = collect_pairs(items, output, workers=stage["workers"], worker_module=WORKER_MODULE)
    atomic_json(
        output / "summary.json",
        {
            "task": VERSION,
            "denominator": len(items),
            "model_calls": 0,
            "total_steps": sum(row["steps_executed"] or 0 for row in receipts),
            "total_tool_calls": sum(row["tool_calls"] or 0 for row in receipts),
            "wall_s": round(time.monotonic() - started, 6),
            "worker_wall_s": sum(row["wall_s"] for row in receipts),
            "receipts": receipts,
        },
    )
    for row in receipts:
        print(
            f"{row['slot']} {row['status']} success={row['task_success']} "
            f"steps={row['steps_executed']} failure={row['failure_reason']}"
        )


def main() -> int:
    """Run a registered stage or one subprocess slot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--stage")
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
    elif args.stage:
        _stage(args.stage, args.output_root)
    else:
        parser.error("provide --stage")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
