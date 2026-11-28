"""Inspect eccentric-payload geometry and RGB-D without a reset or integration."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import mujoco
import numpy as np
from robosuite.models.grippers import gripper_factory
from robosuite.models.mounts import mount_factory
from robosuite.models.robots.manipulators.panda_robot import Panda
from robosuite.models.tasks import ManipulationTask

from cap_harness.artifacts import atomic_json
from geoevo import eccentric_policy as policy
from geoevo import eccentric_task as task
from geoevo.gate_access_geometry import _arm, _observation


def geometry_report(seed):
    robot = Panda()
    robot.add_mount(mount_factory(robot.default_mount, idn=0))
    hand = gripper_factory(robot.default_gripper, idn=0)
    robot.add_gripper(hand)
    robot.set_base_xpos(robot.base_xpos_offset["table"](task.TABLE_SIZE[0]))
    public = {}
    exec(policy.public_helpers(), public)
    results = []
    renders = []
    for condition in task.CONDITIONS:
        arena, beam, pad = task.scene_objects(seed, condition)
        model = mujoco.MjModel.from_xml_string(ManipulationTask(arena, robot, [beam, pad]).get_xml())
        data = mujoco.MjData(model)
        _arm(data, robot, robot.init_qpos)
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, task.CAMERA_SIZE, task.CAMERA_SIZE) as renderer:
            observation = _observation(model, data, renderer)
            image = observation.cameras[task.CAMERA]
            renders.append((image.rgb.copy(), image.depth_m.copy()))
            marks = public["beam_marks"](observation)
            pad_position = public["target_on"](observation, 2)
            x, y, z = public["beam_center"](marks)
            joints = np.array(public["pose_joints"](x, y, z - .012))
            if policy.TURNED:
                joints[6] += math.pi / 2
            _arm(data, robot, joints)
            contacts = {}
            for gap in (.038, .009):
                for name, sign in zip(hand.joints, (1, -1), strict=True):
                    data.joint(name).qpos[:] = sign * gap
                mujoco.mj_forward(model, data)
                contacts[str(gap)] = sorted({
                    tuple(sorted((a, b)))
                    for c in data.contact[:data.ncon]
                    for a, b in [(model.geom(c.geom1).name, model.geom(c.geom2).name)]
                    if (a.startswith("gripper0_") and b.startswith(("payload_", "table_")))
                    or (b.startswith("gripper0_") and a.startswith(("payload_", "table_")))
                })
            data.joint(beam.joints[0]).qpos[2] += .012
            pitch = .140 if condition == task.CONDITIONS[0] else -.140
            data.joint(beam.joints[0]).qpos[3:] = [math.cos(pitch / 2), 0, -math.sin(pitch / 2), 0]
            lift = np.array(public["pose_joints"](x, y, z - .012 + policy.TRIAL_RISE_M))
            if policy.TURNED:
                lift[6] += math.pi / 2
            _arm(data, robot, lift)
            mujoco.mj_forward(model, data)
            tilted = public["beam_marks"](_observation(model, data, renderer))
        margin = min(np.min(joints - np.array([model.joint(j).range[0] for j in robot.joints])),
                     np.min(np.array([model.joint(j).range[1] for j in robot.joints]) - joints))
        signs = {name for pair in contacts["0.009"] for name in pair if "_pad_collision" in name}
        signed_readout = None if tilted is None else tilted[1][2] - tilted[0][2] - marks[1][2] + marks[0][2]
        results.append({
            "condition": condition, "mass_kg": float(model.body(beam.root_body).mass[0]),
            "offset_m": model.body(beam.root_body).ipos.tolist(), "beam_tip_base_m": marks,
            "pad_base_m": pad_position, "min_joint_margin_rad": float(margin),
            "contact_pairs_at_finger_qpos_m": contacts, "synthetic_pose_pitch_rad": pitch,
            "synthetic_pose_rgbd_difference_m": signed_readout,
            "geometric_clamp": not contacts["0.038"] and len(signs) == 2 and bool(margin > 0),
        })
    identical = all(np.array_equal(left, right) for left, right in zip(*renders, strict=True))
    passed = identical and all(result["geometric_clamp"] for result in results)
    return {"seed": seed, "reset_count": 0, "integrator_steps": 0, "rows": results,
            "identical_initial_visible_scene": identical, "geometric_clamp_passed": passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=41001)
    parser.add_argument("--report-file", type=Path, required=True)
    args = parser.parse_args()
    report = geometry_report(args.seed)
    atomic_json(args.report_file, report)
    if not report["geometric_clamp_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
