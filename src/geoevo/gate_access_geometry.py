"""Reconstruct the frozen v2 gate and sweep v3 commands without time integration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from robosuite.models.arenas import TableArena
from robosuite.models.grippers import gripper_factory
from robosuite.models.mounts import mount_factory
from robosuite.models.objects import BallObject
from robosuite.models.robots.manipulators.panda_robot import Panda
from robosuite.models.tasks import ManipulationTask

from cap_harness.artifacts import atomic_json
from geoevo import decision_window_gate_diagnostic as frozen_approach
from geoevo import decision_window_gate_task as frozen_task
from geoevo import gate_access_policy as policy

DIAGNOSTIC_SEEDS = (39207, 39208)
ENTRY_SEEDS = (39301, 39302)
V2_FROZEN = Path("outputs/decision-window-program/b/development-diagnostic")
JOINT_STEP_RAD = 0.015
DISTANCE_CAP_M = 0.050
TRAVEL_INCREMENT_M = 0.0005
CLOSED_FINGER_M = 0.0005
GEOMETRY_EPSILON_M = 1e-6
STROKE_LIMIT_M = {"handle": .042, "release": .065}
FIRST_STROKES = {
    "handle": policy.RED_PROBE_M,
    "release": policy.RELEASE_COMMAND_M,
}


def _public_namespace():
    namespace = {}
    exec(compile(policy.public_helpers(), "<gate-access-public>", "exec"), namespace)
    return SimpleNamespace(**namespace)


def _scene(seed, condition):
    robot = Panda()
    robot.add_mount(mount_factory(robot.default_mount, idn=0))
    gripper = gripper_factory(robot.default_gripper, idn=0)
    robot.add_gripper(gripper)
    robot.set_base_xpos(robot.base_xpos_offset["table"](frozen_task.TABLE_SIZE[0]))
    arena = TableArena(table_full_size=frozen_task.TABLE_SIZE, table_offset=frozen_task.TABLE_OFFSET)
    arena.set_camera(frozen_task.CAMERA, pos=[-.005, .005, 1.49], quat=[1, 0, 0, 0])
    piece = BallObject(
        name="workpiece", size=[frozen_task.RADIUS], rgba=[.06, .82, .12, 1],
        density=1100, friction=[.65, .004, .0002],
    )
    x, y = frozen_task.layout(seed)
    piece.get_obj().set("pos", frozen_task._xml((x - .072, y, .9184)))
    scene = ManipulationTask(arena, robot, piece)
    frozen_task._fixtures(scene, (x, y), frozen_task.LINKAGE[condition])
    frozen_approach.shift_interfaces(scene)
    model = mujoco.MjModel.from_xml_string(scene.get_xml())
    data = mujoco.MjData(model)
    return model, data, robot, gripper


def _observation(model, data, renderer):
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0
    renderer.update_scene(data, camera=frozen_task.CAMERA, scene_option=options)
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    depth = renderer.render()
    renderer.disable_depth_rendering()
    camera_id = model.camera(frozen_task.CAMERA).id
    focal = .5 * rgb.shape[0] / np.tan(np.deg2rad(model.cam_fovy[camera_id]) / 2)
    intrinsics = np.array([
        [focal, 0, .5 * rgb.shape[1]],
        [0, focal, .5 * rgb.shape[0]],
        [0, 0, 1],
    ])
    base = data.body("robot0_base")
    inverse = base.xmat.reshape(3, 3).T
    matrix = np.eye(4)
    matrix[:3, :3] = (
        inverse @ data.cam_xmat[camera_id].reshape(3, 3) @ np.diag([1., -1., -1.])
    )
    matrix[:3, 3] = inverse @ (data.cam_xpos[camera_id] - base.xpos)
    camera = SimpleNamespace(
        rgb=rgb, depth_m=depth, intrinsics=intrinsics,
        camera_pose=SimpleNamespace(as_matrix=lambda: matrix),
    )
    return SimpleNamespace(cameras={frozen_task.CAMERA: camera})


def _arm(data, robot, joints):
    for name, value in zip(robot.joints, joints, strict=True):
        data.joint(name).qpos[:] = value


def _fixtures(data, condition, red, yellow):
    for name, position in (
        ("handle_q", red), ("chute_q", frozen_task.LINKAGE[condition] * red),
        ("release_q", yellow), ("stopper_q", -1.45 * yellow),
    ):
        data.joint(name).qpos[:] = position


def _paths(start, target, use_saturation):
    if use_saturation:
        # Position controller clips each requested joint increment at 0.05 rad.
        joints = start.copy()
        yield joints.copy()
        while np.any(joints != target):
            next_joints = np.where(
                np.abs(target - joints) <= .050, target,
                joints + np.clip(target - joints, -.050, .050),
            )
            yield from _paths(joints, next_joints, False)
            joints = next_joints
    else:
        count = max(1, int(np.ceil(np.max(np.abs(target - start)) / JOINT_STEP_RAD)))
        for fraction in np.linspace(0, 1, count + 1):
            yield start + fraction * (target - start)


def _pairs(model):
    arm, fixture = set(), set()
    for index in range(model.ngeom):
        geom = model.geom(index)
        if not (geom.contype or geom.conaffinity):
            continue
        if geom.name.startswith(("robot0_", "gripper0_")):
            arm.add(index)
        elif not geom.name.startswith("mount0_"):
            fixture.add(index)
    return arm, fixture


def _contacts(data, arm, fixture):
    for contact in data.contact[:data.ncon]:
        a, b = (int(index) for index in contact.geom)
        if b in arm:
            a, b = b, a
        if a in arm and b in fixture:
            yield a, b, contact


def _nearest(model, data, arm, fixture, target):
    gap = DISTANCE_CAP_M
    names = None
    for a in sorted(arm):
        for b in sorted(fixture - {target}):
            distance = mujoco.mj_geomDistance(model, data, a, b, gap, None)
            if 0 < distance < gap:
                gap = distance
                names = (model.geom(a).name, model.geom(b).name)
    return gap, names


def _sample_stroke(model, data, condition, red, yellow, name, direction, travel, arm, fixture):
    target = model.geom(name + "_tab").id
    cap = STROKE_LIMIT_M[name]
    face = []
    palm_contact = []
    first_geometry = []
    while True:
        displacement = direction * travel
        _fixtures(data, condition, displacement if name == "handle" else red,
                  displacement if name == "release" else yellow)
        mujoco.mj_forward(model, data)
        target_contacts = [
            (a, c) for a, b, c in _contacts(data, arm, fixture)
            if b == target and c.dist < -GEOMETRY_EPSILON_M
        ]
        if not target_contacts:
            break
        for a, contact in target_contacts:
            geom_name = model.geom(a).name
            evidence = {
                "geom": geom_name, "world_m": contact.pos.tolist(),
                "slide_m": displacement, "normal_abs_x": abs(float(contact.frame[0])),
                "penetration_m": -float(contact.dist),
            }
            if not first_geometry:
                first_geometry.append(evidence)
            if a == model.geom("gripper0_hand_collision").id:
                palm_contact.append(evidence)
            x_face = data.geom(target).xpos[0] - direction * model.geom(target).size[0]
            if (
                "pad" in geom_name and abs(contact.pos[0] - x_face) <= .002
                and abs(contact.frame[0]) >= .90
            ):
                face.append(evidence)
        if palm_contact or travel >= cap:
            # Contact on the palm is a geometric obstruction. Treating it
            # as an axial actuator would spuriously sweep the tab to its limit.
            break
        travel = min(cap, travel + TRAVEL_INCREMENT_M)
    return travel, target, face, palm_contact, first_geometry


class PathSweep:
    def __init__(self, model, data, robot, gripper, renderer, condition, finger_m, saturated):
        self.model = model
        self.data = data
        self.robot = robot
        self.gripper = gripper
        self.renderer = renderer
        self.condition = condition
        self.saturated = saturated
        self.public = _public_namespace()
        self.arm, self.fixture = _pairs(model)
        self.joints = robot.init_qpos.copy()
        self.red = self.yellow = 0.
        self.turned = False
        for name, sign in zip(gripper.joints, (1, -1), strict=True):
            data.joint(name).qpos[:] = sign * finger_m
        _arm(data, robot, self.joints)
        _fixtures(data, condition, self.red, self.yellow)
        mujoco.mj_forward(model, data)
        self.origins = self._bind()
        self.interpolation = "native_clipped_increments" if saturated else "joint_segment"

    def _bind(self):
        observation = _observation(self.model, self.data, self.renderer)
        return {name: self.public.visible(observation, name)
                for name in ("handle", "release", "chute", "payload", "target")}

    def _rebind(self, name, origin):
        observation = _observation(self.model, self.data, self.renderer)
        return (
            self.public.bound_handle(observation, name, origin),
            self.public.visible(observation, "chute"),
        )

    def _segment(self, phase, name, direction, xyz, turned, travel):
        target_joints = np.array(self.public.contact_joints(xyz, turned))
        target_id = self.model.geom(name + "_tab").id
        minimum_gap = (DISTANCE_CAP_M, None, None)
        lowest_margin = np.inf
        contacts = {}
        palm_contacts = {}
        pads = {}
        initial_engagement = None
        sample_count = 0
        if phase in ("push", "unload", "lift"):
            site = self.data.site(self.gripper.important_sites["grip_site"])
            base = self.data.body("robot0_base")
            start_xyz = base.xmat.reshape(3, 3).T @ (site.xpos - base.xpos)
            positions = self.public.contact_segments(start_xyz, xyz)
        else:
            positions = [xyz]
        commands = [np.array(self.public.contact_joints(point, turned)) for point in positions]
        joint_track = [
            joints for first, second in zip([self.joints, *commands[:-1]], commands, strict=True)
            for joints in _paths(first, second, self.saturated)
        ]
        ranges = np.stack([self.model.joint(joint).range for joint in self.robot.joints])
        for index, joints in enumerate(joint_track):
            sample_count += 1
            _arm(self.data, self.robot, joints)
            lowest_margin = min(lowest_margin, np.min(joints - ranges[:, 0]),
                                np.min(ranges[:, 1] - joints))
            if phase == "push":
                travel, _, face, palm, first = _sample_stroke(
                    self.model, self.data, self.condition, self.red, self.yellow,
                    name, direction, travel, self.arm, self.fixture,
                )
                if first and initial_engagement is None:
                    initial_engagement = {"sample": index, **first[0]}
                for evidence in face:
                    pads.setdefault(evidence["geom"], {"sample": index, **evidence})
                for evidence in palm:
                    palm_contacts.setdefault(evidence["geom"], {"sample": index, **evidence})
            else:
                mujoco.mj_forward(self.model, self.data)
            for arm, fixture, contact in _contacts(self.data, self.arm, self.fixture):
                if contact.dist >= -GEOMETRY_EPSILON_M:
                    continue
                arm_name, fixture_name = self.model.geom(arm).name, self.model.geom(fixture).name
                key = arm_name, fixture_name
                existing = contacts.get(key)
                if existing is None or -contact.dist > existing["penetration_m"]:
                    contacts[key] = {
                        "sample": index, "arm_geom": arm_name, "fixture_geom": fixture_name,
                        "world_m": contact.pos.tolist(), "penetration_m": -float(contact.dist),
                        "target": fixture == target_id,
                    }
            distance, names = _nearest(self.model, self.data, self.arm, self.fixture, target_id)
            if distance < minimum_gap[0]:
                minimum_gap = (distance, names, index)
        self.joints = target_joints
        site = self.data.site(self.gripper.important_sites["grip_site"])
        base = self.data.body("robot0_base")
        achieved = base.xmat.reshape(3, 3).T @ (site.xpos - base.xpos)
        data = {
            "phase": phase, "target_base_m": xyz, "target_joints_rad": target_joints.tolist(),
            "command_points_base_m": positions,
            "fk_target_error_m": float(np.linalg.norm(achieved - xyz)),
            "minimum_joint_range_margin_rad": float(lowest_margin), "samples": sample_count,
            "minimum_positive_non_target_gap_m": minimum_gap[0],
            "minimum_gap_pair": minimum_gap[1], "minimum_gap_sample": minimum_gap[2],
            "intersections": list(contacts.values()), "target_palm_contacts": list(palm_contacts.values()),
            "positive_axial_pad_faces": list(pads.values()),
            "first_target_surface": initial_engagement,
        }
        return data, travel

    def stroke(self, name, direction):
        origin = self.origins[name]
        current, _ = self._rebind(name, origin)
        if current is None:
            return {"name": name, "binding_before": None, "admitted": False}
        signed_direction, targets = self.public.handle_targets(
            current, origin, direction * FIRST_STROKES[name], name,
        )
        if signed_direction != direction:
            raise ValueError("Unexpected initial stroke direction")
        schedule = [("stage", targets["stage"], self.turned)]
        if not self.turned:
            schedule.append(("wrist_turn", targets["stage"], True))
        schedule.extend((phase, targets[phase], True) for phase in ("engage", "push"))
        unload, lift = self.public.unload_targets(targets["push"], direction, targets["stage"][2])
        schedule.extend((
            ("unload", unload, True), ("lift", lift, True), ("clear", targets["clear"], True),
        ))
        segments = []
        travel = 0.
        for phase, position, turned in schedule:
            result, travel = self._segment(phase, name, direction, position, turned, travel)
            segments.append(result)
            if phase == "push":
                if name == "handle":
                    self.red = direction * travel
                else:
                    self.yellow = direction * travel
        self.turned = True
        rebound, chute = self._rebind(name, origin)
        read_back = None if rebound is None else direction * (rebound[0] - current[0])
        minimum_travel = .010 if name == "handle" else .039 / 1.45
        minimum_readback = policy.READOUT_MARGIN_M if name == "handle" else policy.RELEASE_READOUT_M
        chute_readout = None if chute is None else chute[1] - self.origins["chute"][1]
        blocking = [
            collision
            for segment in segments
            for collision in segment["intersections"]
            if not collision["target"] or "hand_collision" in collision["arm_geom"]
        ]
        no_precontact = all(
            not segment["intersections"] for segment in segments
            if segment["phase"] in ("stage", "wrist_turn", "engage", "lift", "clear")
        )
        admitted = (
            not blocking and no_precontact
            and any(row["positive_axial_pad_faces"] for row in segments)
            and not any(row["target_palm_contacts"] for row in segments)
            and all(row["minimum_joint_range_margin_rad"] > 0 for row in segments)
            and travel >= minimum_travel and read_back is not None and read_back >= minimum_readback
            and (name == "release" or (chute_readout is not None
                 and abs(chute_readout) >= policy.READOUT_MARGIN_M))
        )
        return {
            "name": name, "direction": direction, "binding_before_base_m": current,
            "binding_after_base_m": rebound, "directed_rebind_m": read_back,
            "chute_readout_m": chute_readout,
            "geometric_slide_m": direction * travel,
            "geometric_stopper_m": -1.45 * self.yellow,
            "admitted": admitted, "segments": segments,
        }


def geometry_report():
    modules = (frozen_task, frozen_approach)
    for module in modules:
        frozen = V2_FROZEN / "frozen-source" / f"{module.__name__}.py"
        if frozen.read_bytes() != Path(module.__file__).read_bytes():
            raise ValueError(f"v2 archive differs from the model source: {frozen}")
    rows = []
    for seed in (*DIAGNOSTIC_SEEDS, *ENTRY_SEEDS):
        for condition in frozen_task.CONDITIONS:
            model, data, robot, gripper = _scene(seed, condition)
            with mujoco.Renderer(model, frozen_task.CAMERA_SIZE, frozen_task.CAMERA_SIZE) as renderer:
                for direction in (1, -1):
                    for saturated in (False, True):
                        sweep = PathSweep(model, data, robot, gripper, renderer, condition, CLOSED_FINGER_M, saturated)
                        red = sweep.stroke("handle", direction)
                        yellow = sweep.stroke("release", 1)
                        rows.append({
                            "seed": seed, "condition": condition, "first_red_direction": direction,
                            "finger_qpos_m": CLOSED_FINGER_M, "sweep": sweep.interpolation,
                            "initial_rgbd_base_m": sweep.origins,
                            "red": red, "yellow": yellow, "admitted": red["admitted"] and yellow["admitted"],
                        })
    return {
        "version": policy.VERSION, "physics": frozen_approach.VERSION,
        "diagnostic_seeds": DIAGNOSTIC_SEEDS, "entry_candidate_seeds": ENTRY_SEEDS,
        "physical_launches": 0, "mujoco_time_integration": False,
        "joint_sample_max_delta_rad": JOINT_STEP_RAD, "travel_increment_m": TRAVEL_INCREMENT_M,
        "joint_controller_saturation_rad": .05, "distance_cap_m": DISTANCE_CAP_M,
        "contact_segment_m": policy.STROKE_SEGMENT_M,
        "assumptions": [
            "Forward kinematics and rendered frames only. The workpiece remains at the registered initial pose.",
            "Target slides are shifted rigidly along their axes by sampled contact geometry; the coupling moves "
            "the chute and stopper at their registered ratio. This does not predict force or achieved travel.",
            "Both coordinated and independently saturated commanded joint curves are swept. Dynamic tracking "
            "and retraction from a measured push endpoint are assessed in G1.",
            "The checked gripper pose is closed as after the common entry tool. Fixed Panda and mount body "
            "contacts are excluded.",
        ],
        "rows": rows,
        "g1_admitted": all(row["admitted"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-file", type=Path, required=True)
    args = parser.parse_args()
    result = geometry_report()
    atomic_json(args.report_file, result)
    print(json.dumps({
        "physical_launches": 0, "cases": len(result["rows"]),
        "g1_admitted": result["g1_admitted"], "report": str(args.report_file),
    }))


if __name__ == "__main__":
    main()
