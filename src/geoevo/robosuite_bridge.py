"""A single-arm, contact-driven slider task with public RGB-D feedback."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from robosuite.controllers import load_controller_config
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask

from cap_harness.contracts import CameraObservation, Observation, Segmentation
from cap_harness.geometry import mask_to_point_cloud
from cap_harness.robosuite.adapter import RobosuiteAdapter
from cap_harness.robosuite.registry import RobosuiteTaskMetadata, RobosuiteTaskRegistry

if TYPE_CHECKING:
    from cap_harness.artifacts import RunRecorder

CAMERA = "agentview"
CAMERA_SIZE = 128
TASK = RobosuiteTaskMetadata(
    task_name="slider_open_and_clear",
    environment="SliderOpenAndClear",
    language="Push the red slider open along its rail, then lift the hand clear of it.",
    robots=("Panda",),
    camera_names=(CAMERA,),
    family="geoevo_mechanism",
)

TABLE_SIZE = (0.8, 0.8, 0.05)
TABLE_OFFSET = (0.0, 0.0, 0.8)
OPEN_TRAVEL_M = 0.075
CLEAR_HAND_Z_M = 1.015  # World height in this fixed tabletop fixture.
RETREAT_HAND_X_M = -0.04  # World x, behind the initial slider body.
RETREAT_TASK = replace(
    TASK,
    language=(
        "Push the red slider open along its rail, then lift the hand clear "
        "and park it behind the rail, toward the robot base."
    ),
)
GOAL_TASKS = {"open_clear": TASK, "open_retreat": RETREAT_TASK}

# Host configuration. Only passive joint parameters vary between R0 conditions.
SLIDE_RESISTANCE = {
    "m1": (0.8, 1.0),
    "mild": (0.8, 1.0),
    "high": (6.0, 5.0),
}


class SliderOpenAndClear(SingleArmEnv):
    """Robosuite Panda and table with one passive, travel-limited slide joint."""

    def __init__(self, *, condition: str, goal: str, **kwargs: object) -> None:
        self.slide_damping, self.slide_frictionloss = SLIDE_RESISTANCE[condition]
        self.retreat_required = goal == "open_retreat"
        super().__init__(**kwargs)

    def _load_model(self) -> None:
        super()._load_model()
        robot = self.robots[0].robot_model
        robot.set_base_xpos(robot.base_xpos_offset["table"](TABLE_SIZE[0]))
        arena = TableArena(table_full_size=TABLE_SIZE, table_offset=TABLE_OFFSET)
        arena.set_camera(CAMERA, pos=[0.02, -0.07, 1.55], quat=[1, 0, 0, 0])
        self.slider = BoxObject(
            name="red_slider",
            size=[0.025, 0.035, 0.075],
            rgba=[0.92, 0.05, 0.05, 1.0],
            joints=[
                {
                    "type": "slide",
                    "axis": "1 0 0",
                    "limited": "true",
                    "range": "0 0.14",
                    "damping": str(self.slide_damping),
                    "frictionloss": str(self.slide_frictionloss),
                }
            ],
        )
        self.slider.get_obj().set("pos", "0.02 0 0.88")
        self.model = ManipulationTask(
            mujoco_arena=arena, mujoco_robots=robot, mujoco_objects=self.slider
        )

    def endpoint(self) -> dict[str, float | bool]:
        """Read native state for host evaluation only."""
        travel = float(self.sim.data.get_joint_qpos(self.slider.joints[0]))
        hand_x, _, hand_z = map(float, self._eef_xpos)
        touching = self.check_contact(self.robots[0].gripper, self.slider)
        hand_clear = hand_z >= CLEAR_HAND_Z_M and not touching
        scores = {
            "slider_travel_m": travel,
            "hand_world_z_m": hand_z,
            "slider_contact": touching,
            "slider_open": travel >= OPEN_TRAVEL_M,
            "hand_clear": hand_clear,
        }
        if self.retreat_required:
            scores["hand_world_x_m"] = hand_x
            scores["hand_retreated"] = hand_clear and hand_x <= RETREAT_HAND_X_M
        return scores

    def _check_success(self) -> bool:
        endpoint = self.endpoint()
        return bool(
            endpoint["slider_open"]
            and endpoint["hand_clear"]
            and endpoint.get("hand_retreated", True)
        )

    def reward(self, action: object = None) -> float:
        """Keep native rewards neutral; the experiment scores the endpoint separately."""
        return 0.0


class SliderInvalidDepthAdapter(RobosuiteAdapter):
    """Exercise the public no-valid-depth path while preserving native physics."""

    def _camera_observation(self, name: str) -> CameraObservation:
        observation = super()._camera_observation(name)
        return replace(observation, depth_m=np.zeros_like(observation.depth_m))


def make_adapter(
    recorder: RunRecorder | None,
    *,
    max_steps: int,
    condition: str = "m1",
    goal: str = "open_clear",
    invalid_sensor: bool = False,
) -> RobosuiteAdapter:
    """Create a dedicated registry and a fresh native environment per request."""

    def make_env(task: RobosuiteTaskMetadata) -> SliderOpenAndClear:
        return SliderOpenAndClear(
            condition=condition,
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
        registry=RobosuiteTaskRegistry((GOAL_TASKS[goal],)),
        env_factory=make_env,
        run_observer=recorder,
        camera_height=CAMERA_SIZE,
        camera_width=CAMERA_SIZE,
        horizon=max_steps,
    )


def read_public_sample(observation: Observation) -> dict[str, object]:
    """Read a visible color patch and arm state in the public robot base frame."""
    camera = observation.cameras[CAMERA]
    robot = observation.robot_state
    red, green, blue = np.moveaxis(camera.rgb.astype(float), -1, 0)
    mask = (red > 1.5 * np.maximum(green, blue)) & (camera.depth_m > 0)
    pixel_count = int(mask.sum())
    point = None
    if pixel_count >= 8:
        segmentation = Segmentation(
            mask=mask, frame=camera.frame, camera_name=CAMERA, label="red slider", score=1.0
        )
        cloud = mask_to_point_cloud(camera, segmentation, target_frame=robot.base_frame)
        point = np.median(cloud.points, axis=0).tolist()
    return {
        "frame": robot.base_frame,
        "timestamp_s": observation.timestamp_s,
        "camera_timestamp_s": camera.timestamp_s,
        "robot_timestamp_s": robot.timestamp_s,
        "camera": CAMERA,
        "slider_visible": point is not None,
        "slider_pixels": pixel_count,
        "slider_visible_median_m": point,
        "end_effector_m": robot.end_effector_poses["primary"].position.tolist(),
        "joint_positions_rad": robot.joint_positions["primary"].tolist(),
    }
