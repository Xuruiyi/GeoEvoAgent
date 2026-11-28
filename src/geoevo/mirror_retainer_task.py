"""Robosuite rocker with real mirrored bearing stops and a loose payload."""

import argparse
from functools import partial
import json
from pathlib import Path
import random
from xml.etree.ElementTree import SubElement

import mujoco
import numpy as np
from robosuite.controllers import load_controller_config
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask

from cap_harness.robosuite.adapter import RobosuiteAdapter
from cap_harness.robosuite.registry import RobosuiteTaskMetadata, RobosuiteTaskRegistry
from geoevo.experiments import ExperimentRequest, execute_episode
from geoevo.retainer_task import CLEAR_HAND_Z, PAYLOAD_HALF, PAYLOAD_LIFT_Z, PLACEMENT_XY_TOLERANCE
from geoevo.robosuite_bridge import CAMERA, CAMERA_SIZE, TABLE_OFFSET, TABLE_SIZE

VERSION = 'mirror-retainer-rocker-v1'
GOAL = 'rocker_release_pick_place'
CONDITIONS = ('left_stop', 'right_stop')
SIDES = (-1, 1)
DECK_Z = 0.847
DECK_HALF = (0.072, 0.089, 0.006)
STOP_GAPS = (0.002, 0.017)
STOP_Y = 0.060
MIN_RELEASE_RAD = 0.145
CLEAR_TICKS = 3
PLACED_TICKS = 4
PLACED_SPEED = 0.020
LOSS_TICKS = 3
LOSS_MARGIN = 0.005
LOSS_BELOW_DECK = 0.013
STAGES = (
    'before_q', 'q_approach', 'q_contact', 'q_retract', 'after_q',
    'u_approach', 'u_feel', 'u_commit', 'u_retract',
    'recovery_approach', 'recovery_feel', 'recovery_commit', 'recovery_retract',
    'after_stroke', 'pick_binding', 'after_u',
)
TASK = RobosuiteTaskMetadata(
    task_name='mirror_retainer_pick_and_place', environment='MirroredRockerPickPlace',
    language=(
        'From the closed load-bearing cradle, press either red ear until the cradle rocks '
        'through its release stroke. Withdraw the hand and wait for it to be clear of the '
        'cradle before lifting the seated green cube. Put the cube at the center of the blue '
        'pad, release it and raise the hand clear. Keep the cube inside the cradle until '
        'you grasp and lift it. The seated cradle can be approached and released on either side.'
    ),
    robots=('Panda',), camera_names=(CAMERA,), family='geoevo_mechanism',
)


def xml(values):
    return ' '.join(map(str, values))


def layout(seed):
    rng = random.Random(seed)
    return ((-0.042 + rng.uniform(-0.008, 0.008), rng.uniform(-0.010, 0.010)),
            (0.053 + rng.uniform(-0.009, 0.009), 0.164 + rng.uniform(-0.010, 0.010)))


def update_score(state, sample):
    """Evaluate one controller tick without consulting the public program."""
    step = sample['step']
    if state['unlock_step'] is None and any(sample['ear_touch']) and abs(sample['roll_rad']) >= MIN_RELEASE_RAD:
        state['unlock_step'] = step
    if state['unlock_step'] is not None and state['unload_step'] is None:
        state['clear_ticks'] = 0 if sample['hand_on_rocker'] else state['clear_ticks'] + 1
        if state['clear_ticks'] >= CLEAR_TICKS:
            state['unload_step'] = step
    if sample['grasp'] and sample['payload_m'][2] >= PAYLOAD_LIFT_Z:
        if state['unload_step'] is None:
            state['physical_violations'].setdefault('lift_before_rocker_release', step)
        elif state['lift_step'] is None:
            state['lift_step'] = step
    outside = any(abs(value) > edge + LOSS_MARGIN
                  for value, edge in zip(sample['payload_in_rocker_m'][:2], DECK_HALF, strict=False))
    below = sample['payload_in_rocker_m'][2] < DECK_HALF[2] + PAYLOAD_HALF - LOSS_BELOW_DECK
    lost = (state['lift_step'] is None and not sample['grasp'] and not sample['on_rocker']
            and outside and below)
    state['outside_ticks'] = state['outside_ticks'] + 1 if lost else 0
    if state['outside_ticks'] >= LOSS_TICKS:
        state['physical_violations'].setdefault('payload_departed_cradle', step - LOSS_TICKS + 1)
    centered = max(map(abs, sample['pad_error_m'])) <= PLACEMENT_XY_TOLERANCE
    placed = (state['lift_step'] is not None and sample['on_pad'] and not sample['grasp']
              and not sample['hand_on_payload'] and centered and sample['speed_m_per_s'] <= PLACED_SPEED)
    state['placed_ticks'] = state['placed_ticks'] + 1 if placed else 0
    if state['placed_ticks'] >= PLACED_TICKS and state['place_step'] is None:
        state['place_step'] = step


def new_score():
    return dict(unlock_step=None, unload_step=None, lift_step=None, place_step=None,
                clear_ticks=0, outside_ticks=0, placed_ticks=0, physical_violations={})


def hand_clear(sample):
    return (sample['hand_m'][2] >= CLEAR_HAND_Z and not sample['hand_on_rocker']
            and not sample['hand_on_payload'])


def succeeded(state, sample):
    return state['placed_ticks'] >= PLACED_TICKS and hand_clear(sample) and not state['physical_violations']


class MirroredRockerPickPlace(SingleArmEnv):
    def __init__(self, *, condition, seed, contact_log, **kwargs):
        self.condition = condition
        self.rocker_xy, self.pad_xy = layout(seed)
        self.contact_log = contact_log
        super().__init__(**kwargs)

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0].robot_model
        robot.set_base_xpos(robot.base_xpos_offset['table'](TABLE_SIZE[0]))
        arena = TableArena(table_full_size=TABLE_SIZE, table_offset=TABLE_OFFSET)
        arena.set_camera(CAMERA, pos=[0.02, 0.025, 1.47], quat=[1, 0, 0, 0])
        self.rocker = BoxObject(
            name='rocker', size=DECK_HALF, rgba=[0.28, 0.28, 0.28, 1],
            density=750, friction=[0.68, 0.015, 0.002], joints=[{
                'type': 'hinge', 'axis': '1 0 0', 'limited': 'true', 'range': '-0.34 0.34',
                'damping': '0.075', 'stiffness': '1.3', 'frictionloss': '0.003',
            }],
        )
        body = self.rocker.get_obj()
        body.set('pos', xml((*self.rocker_xy, DECK_Z)))
        self.ear_names = tuple(f'rocker_ear_{index}_collision' for index in range(2))
        for side, name in zip(SIDES, self.ear_names, strict=True):
            shape = dict(type='box', pos=xml((-0.043, side * 0.066, 0.024)), size='0.022 0.016 0.018')
            SubElement(body, 'geom', name=name, **shape, mass='0.048', group='0', friction='0.9 0.005 0.001')
            SubElement(body, 'geom', name=name.replace('collision', 'visual'), **shape,
                       rgba='0.91 0.04 0.04 1', contype='0', conaffinity='0', mass='0', group='1')
        self.stops = []
        high_side = -1 if self.condition == 'left_stop' else 1
        for index, side in enumerate(SIDES):
            stop = BoxObject(name=f'bearing_stop_{index}', size=[0.029, 0.006, 0.007],
                             rgba=[0.28, 0.28, 0.28, 1], joints=None, friction=[0.55, 0.01, 0.001])
            gap = STOP_GAPS[side != high_side]
            stop.get_obj().set('pos', xml((self.rocker_xy[0], self.rocker_xy[1] + side * STOP_Y,
                                          DECK_Z - DECK_HALF[2] - gap - 0.007)))
            self.stops.append(stop)
        self.cube = BoxObject(name='payload', size=[PAYLOAD_HALF] * 3, rgba=[0.04, 0.82, 0.10, 1],
                              density=550, friction=[0.95, 0.012, 0.002])
        self.cube_start = (self.rocker_xy[0] + 0.015, self.rocker_xy[1],
                           DECK_Z + DECK_HALF[2] + PAYLOAD_HALF + 0.0004)
        self.cube.get_obj().set('pos', xml(self.cube_start))
        self.pad = BoxObject(name='receiving_pad', size=[0.048, 0.045, 0.005],
                             rgba=[0.04, 0.16, 0.91, 1], joints=None, friction=[0.9, 0.008, 0.001])
        self.pad.get_obj().set('pos', xml((*self.pad_xy, 0.805)))
        self.model = ManipulationTask(mujoco_arena=arena, mujoco_robots=robot,
                                      mujoco_objects=[self.rocker, self.cube, self.pad, *self.stops])

    def _setup_references(self):
        super()._setup_references()
        model = self.sim.model
        self.cube_id = model.body_name2id(self.cube.root_body)
        self.rocker_id = model.body_name2id(self.rocker.root_body)
        self.stop_ids = [model.body_name2id(stop.root_body) for stop in self.stops]
        self.ears = [model.geom_name2id(name) for name in self.ear_names]
        self.rocker_geoms = {model.geom_name2id(name) for name in self.rocker.contact_geoms} | set(self.ears)
        self.stop_geoms = [{model.geom_name2id(name) for name in stop.contact_geoms} for stop in self.stops]
        self.cube_geoms = {model.geom_name2id(name) for name in self.cube.contact_geoms}
        self.hand_geoms = {model.geom_name2id(name) for name in self.robots[0].gripper.contact_geoms}

    def _reset_internal(self):
        super()._reset_internal()
        self.sim.data.set_joint_qpos(self.rocker.joints[0], 0.0)
        self.sim.data.set_joint_qpos(self.cube.joints[0], (*self.cube_start, 1, 0, 0, 0))
        self.score = new_score()

    def reward(self, action=None):
        return 0.0

    def _sample(self):
        sim = self.sim
        rocker_xyz = sim.data.body_xpos[self.rocker_id]
        cube_xyz = sim.data.body_xpos[self.cube_id]
        rocker_rotation = sim.data.body_xmat[self.rocker_id].reshape(3, 3)
        stop_loads, ear_touch = [0.0, 0.0], [False, False]
        hand_on_rocker, on_rocker = False, False
        force = np.zeros(6)
        for index, contact in enumerate(sim.data.contact[:sim.data.ncon]):
            pair = {contact.geom1, contact.geom2}
            if not pair & self.rocker_geoms:
                continue
            if pair & self.hand_geoms:
                hand_on_rocker = True
                for side, geom in enumerate(self.ears):
                    ear_touch[side] |= geom in pair
            if pair & self.cube_geoms:
                on_rocker = True
            for side, geoms in enumerate(self.stop_geoms):
                if pair & geoms:
                    mujoco.mj_contactForce(sim.model._model, sim.data._data, index, force)
                    stop_loads[side] += max(0.0, float(force[0]))
        gripper = self.robots[0].gripper
        return {
            'step': self.timestep, 'roll_rad': float(sim.data.get_joint_qpos(self.rocker.joints[0])),
            'roll_speed_rad_s': float(sim.data.get_joint_qvel(self.rocker.joints[0])),
            'rocker_m': rocker_xyz.tolist(), 'rocker_quat': sim.data.body_xquat[self.rocker_id].tolist(),
            'stop_normal_n': stop_loads, 'ear_touch': ear_touch, 'hand_on_rocker': hand_on_rocker,
            'ear_centers_m': [sim.data.geom_xpos[geom].tolist() for geom in self.ears],
            'payload_m': cube_xyz.tolist(), 'payload_quat': sim.data.body_xquat[self.cube_id].tolist(),
            'payload_in_rocker_m': (rocker_rotation.T @ (cube_xyz - rocker_xyz)).tolist(),
            'on_rocker': on_rocker, 'grasp': bool(self._check_grasp(gripper, self.cube)),
            'on_pad': bool(self.check_contact(self.cube, self.pad)),
            'hand_on_payload': bool(self.check_contact(gripper, self.cube)),
            'hand_m': self._eef_xpos.tolist(), 'pad_error_m': (cube_xyz[:2] - self.pad_xy).tolist(),
            'speed_m_per_s': float(np.linalg.norm(sim.data.get_joint_qvel(self.cube.joints[0])[:3])),
        }

    def step(self, action):
        result = super().step(action)
        sample = self._sample()
        update_score(self.score, sample)
        self.contact_log.write(json.dumps(sample, separators=(',', ':')) + '\n')
        return result

    def endpoint(self):
        sample = self._sample()
        if self.timestep == 0 and self.contact_log.tell() == 0:
            self.contact_log.write(json.dumps(sample, separators=(',', ':')) + '\n')
        return {
            **self.score, 'sample': sample, 'condition': self.condition,
            'stop_body_positions_m': [self.sim.data.body_xpos[index].tolist() for index in self.stop_ids],
            'slider_open': self.score['unlock_step'] is not None, 'hand_clear': hand_clear(sample),
        }

    def _check_success(self):
        return succeeded(self.score, self._sample())


def make_adapter(recorder, *, max_steps, condition, goal, seed, invalid_sensor, contact_log):
    if condition not in CONDITIONS or goal != GOAL or invalid_sensor:
        raise ValueError('Unknown mirrored-rocker assignment')

    def make_env(metadata):
        return MirroredRockerPickPlace(
            condition=condition, seed=seed, contact_log=contact_log, robots=metadata.robots,
            controller_configs=load_controller_config(default_controller='JOINT_POSITION'),
            initialization_noise=None, has_offscreen_renderer=True, use_camera_obs=True,
            camera_names=metadata.camera_names, camera_heights=CAMERA_SIZE, camera_widths=CAMERA_SIZE,
            camera_depths=True, horizon=max_steps, hard_reset=False,
        )

    return RobosuiteAdapter(registry=RobosuiteTaskRegistry((TASK,)), env_factory=make_env,
                            run_observer=recorder, camera_height=CAMERA_SIZE,
                            camera_width=CAMERA_SIZE, horizon=max_steps)


def host_constraints(endpoint):
    yield from endpoint['physical_violations']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    case = args.output_root
    request = ExperimentRequest(**json.loads((case / 'request.json').read_text()))
    with (case / 'native-contact.jsonl').open('x', encoding='utf-8', buffering=1) as contact_log:
        execute_episode(
            request, case, task=TASK,
            adapter_factory=partial(make_adapter, seed=request.seed, contact_log=contact_log),
            save_public_entry=True, save_public_stages=STAGES, host_constraint_events=host_constraints,
        )


if __name__ == '__main__':
    main()
