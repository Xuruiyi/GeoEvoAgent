"""Read-only native integration evidence for the frozen v6 button task."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path

OPEN_M = 0.075
PRESS_M = 0.009
LIMIT_M = 0.015
CLEAR_Z_M = 1.015
CONTROL_S = 0.05
SUBSTEP_S = 0.002
SUBSTEPS = 25
TRACE = "evaluation/button-integrators.jsonl"
NATIVE = "evaluation/button-native.json"
# Compact trace rows, in the integrator order. Contact and hand height describe
# the solved position at t0. qpos at t1 records the actual integrated travel.
FIELDS = (
    "t0_s", "t1_s", "slider_before_m", "button_before_m", "slider_after_m",
    "button_after_m", "slider_contact", "button_contact", "button_normal_force_n",
    "hand_world_z_m",
)
EXPECTED_MODEL = {
    "button_name": "blue_button_joint0",
    "slider_name": "red_slider_joint0",
    "button_axis": [0.0, 0.0, -1.0],
    "slider_axis": [1.0, 0.0, 0.0],
    "button_range_m": [0.0, LIMIT_M],
    "slider_range_m": [0.0, 0.14],
    "button_stiffness_n_per_m": 1600.0,
    "button_damping": 0.8,
    "slider_damping": 0.8,
    "slider_frictionloss": 1.0,
    "button_reference_m": 0.0,
    "joint_types": [2, 2],  # mjJNT_SLIDE, meter-valued qpos.
    "joint_limited": [True, True],
    "control_timestep_s": CONTROL_S,
    "declared_model_timestep_s": SUBSTEP_S,
    "native_model_timestep_s": SUBSTEP_S,
    "substeps_per_control": SUBSTEPS,
    # mjINT_EULER. mj_step computes contact before integrating qpos.
    "native_integrator": 0,
}


def _clock(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=1e-8)


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _clear(z: float, slider_contact: bool, button_contact: bool) -> bool:
    return z >= CLEAR_Z_M and not slider_contact and not button_contact


def _at(step: int, substep: int, time_s: float) -> dict:
    return {"step": step, "substep": substep, "time_s": time_s}


def _finite(values) -> bool:
    return all(type(v) in (int, float) and math.isfinite(v) for v in values)


def score(
    native: dict, controls: Sequence[dict], expected_steps: int,
    old: dict, *, button_position: Sequence[float],
) -> dict:
    """Validate continuous coverage, recompute old phase metrics, and score new phases."""
    _check(native["errors"] == [], "native readback errors: " + "; ".join(native["errors"]))
    _check(native["fields"] == list(FIELDS), "unexpected integration trace fields")
    _check(all(native["model"].get(k) == v for k, v in EXPECTED_MODEL.items()),
           "native joint, hard spring, integration method or timestep differs from v6")
    _check(native["model"]["button_world_origin_m"] == [
        button_position[0], button_position[1], button_position[2] - 0.005,
    ], "native button origin differs from the frozen layout")
    _check(native["model"]["button_qpos_address"] != native["model"]["slider_qpos_address"],
           "button and slider qpos addresses must be distinct")
    initial = native["initial"]
    _check(initial["time_s"] == 0.0 and initial["step"] == 0,
           "readback does not start at the physical reset")
    _check(initial["button_travel_m"] == old["initial"]["button_travel_m"]
           and initial["slider_travel_m"] == old["initial"]["slider_travel_m"],
           "reset qpos disagrees with native v6 readback")
    _check(len(controls) == expected_steps and expected_steps > 0, "missing or extra control steps")
    previous_time = initial["time_s"]
    prev_slide, prev_button = initial["slider_travel_m"], initial["button_travel_m"]
    peak = prev_button
    violations = _at(0, 0, previous_time) if peak > LIMIT_M else None
    opened = _at(0, 0, previous_time) if prev_slide >= OPEN_M else None
    touched = pressed = cleared = None
    contact_peak = None
    old_open = old_touch = old_press = None
    old_peak = 0.0
    old_slider_contacts = old_button_contacts = 0
    for step, control in enumerate(controls, 1):
        _check(control["step"] == step and len(control["integrations"]) == SUBSTEPS,
               f"missing, extra, or unordered integrations at control step {step}")
        for substep, row in enumerate(control["integrations"], 1):
            _check(len(row) == len(FIELDS), f"invalid integration row at step {step}/{substep}")
            t0, t1, slide0, button0, slide1, button1, slide_touch, button_touch, normal, hand_z = row
            _check(_finite((t0, t1, slide0, button0, slide1, button1, normal, hand_z))
                   and type(slide_touch) is bool and type(button_touch) is bool
                   and normal >= 0.0 and (button_touch or normal == 0.0),
                   f"missing native travel, contact, or time at {step}/{substep}")
            _check(_clock(t0, previous_time) and _clock(t1, t0 + SUBSTEP_S)
                   and slide0 == prev_slide and button0 == prev_button,
                   f"discontinuous physics clock or qpos at {step}/{substep}")
            pre = _at(step, substep, t0)
            post = _at(step, substep, t1)
            if button_touch and touched is None:
                touched = pre
            if opened and t0 > opened["time_s"] and slide0 >= OPEN_M and normal > 0.0:
                contact_peak = button0 if contact_peak is None else max(contact_peak, button0)
                if button0 >= PRESS_M and pressed is None:
                    pressed = pre
            if pressed:
                cleared = (cleared or pre) if _clear(hand_z, slide_touch, button_touch) else None
            if opened is None and slide1 >= OPEN_M:
                opened = post
            if violations is None and button1 > LIMIT_M:
                violations = post
            peak = max(peak, button1)
            previous_time, prev_slide, prev_button = t1, slide1, button1
        _check(_clock(previous_time, step * CONTROL_S), f"native clock differs from control step {step}")
        # The original v6 _post_action read integrated qpos and its native cached
        # pre-integration contact set. Reproduce that older rule independently.
        if slide1 >= OPEN_M and old_open is None:
            old_open = step
        old_slider_contacts += slide_touch
        old_button_contacts += button_touch
        if button_touch:
            old_touch = old_touch or step
            if slide1 >= OPEN_M and step > old_open:
                old_peak = max(old_peak, button1)
                if button1 >= PRESS_M and old_press is None:
                    old_press = step
    final = native["final"]
    _check(final["step"] == expected_steps and _clock(final["time_s"], previous_time)
           and final["slider_travel_m"] == prev_slide and final["button_travel_m"] == prev_button
           and _finite((final["hand_world_z_m"],))
           and type(final["slider_contact"]) is bool and type(final["button_contact"]) is bool,
           "terminal geometry or readback is inconsistent with the integrated trace")
    old_clear = _clear(hand_z, slide_touch, button_touch)
    old_fields = {
        "first_open_step": old_open, "first_button_contact_step": old_touch,
        "first_press_after_open_step": old_press, "slider_contact_steps": old_slider_contacts,
        "button_contact_steps": old_button_contacts, "button_peak_travel_after_open_m": old_peak,
        "button_travel_m": prev_button, "slider_travel_m": prev_slide,
        "slider_open": prev_slide >= OPEN_M, "slider_contact": slide_touch,
        "button_contact": button_touch, "hand_world_z_m": hand_z, "hand_clear": old_clear,
        "button_required_travel_m": PRESS_M,
        "successor_complete": old_press is not None and old_clear,
    }
    _check(all(old["final"].get(k) == v for k, v in old_fields.items()),
           "control-step projection disagrees with original v6 scorer")
    old_pass = bool(old_press is not None and old_slider_contacts > 0 and old_clear and prev_slide >= OPEN_M)
    _check(old["endpoint_success"] is old_pass, "v6 endpoint success disagrees with trace")
    terminal_clear = _clear(final["hand_world_z_m"], final["slider_contact"], final["button_contact"])
    if pressed and terminal_clear:
        cleared = cleared or _at(expected_steps, SUBSTEPS, final["time_s"])
    else:
        cleared = None
    return {
        "integrations": expected_steps * SUBSTEPS, "readback_verified": True,
        "old_endpoint_success": old_pass,
        "new_endpoint_success": bool(pressed and cleared and prev_slide >= OPEN_M and not violations),
        "first_open": opened, "first_button_contact": touched, "first_9mm": pressed,
        "first_overtravel": violations, "terminal_clearance_began": cleared,
        "peak_travel_m": peak, "peak_loaded_travel_after_open_m": contact_peak,
        "terminal_clear": terminal_clear, "terminal_button_travel_m": prev_button,
        "original_control_step": {**old_fields, "endpoint_success": old_pass},
    }


class NativeReadback:
    """Keep the v6 env interface and use the native integrator exactly once per update."""

    def __init__(self, env, output: Path):
        self._env = env
        self._output = output
        self._trace = None
        self._evidence = {"fields": list(FIELDS), "errors": []}

    def __getattr__(self, name):
        return getattr(self._env, name)

    def _contact_sets(self, data):
        slider_touch = button_touch = False
        button_ids = []
        for i in range(data.ncon):
            geom1, geom2 = data.contact[i].geom
            if geom2 in self._gripper:
                geom1, geom2 = geom2, geom1
            if geom1 not in self._gripper:
                continue
            if geom2 in self._slider_geoms:
                slider_touch = True
            if geom2 in self._button_geoms:
                button_touch = True
                if data.contact[i].efc_address >= 0:
                    button_ids.append(i)
        return slider_touch, button_touch, button_ids

    def _state(self, data) -> dict:
        slider_touch, button_touch, _ = self._contact_sets(data)
        return {
            "time_s": float(data.time), "step": self._env.timestep,
            "slider_travel_m": float(data.qpos[self._slider_addr]),
            "button_travel_m": float(data.qpos[self._button_addr]),
            "slider_contact": slider_touch, "button_contact": button_touch,
            "hand_world_z_m": float(data.site_xpos[self._hand_site, 2]),
        }

    def reset(self):
        obs = self._env.reset()
        try:
            self._setup()
        except (ValueError, AttributeError, IndexError, OSError) as exc:
            self._evidence["errors"].append(f"reset readback: {exc}")
        return obs

    def _setup(self) -> None:
        import mujoco
        import numpy as np

        env = self._env
        sim = env.sim
        model = sim.model._model
        bj, sj = (sim.model.joint_name2id(body.joints[0]) for body in (env.button, env.slider))
        self._button_addr, self._slider_addr = map(int, model.jnt_qposadr[[bj, sj]])
        bd, sd = model.jnt_dofadr[[bj, sj]]
        self._hand_site = env.robots[0].eef_site_id
        self._gripper, self._slider_geoms, self._button_geoms = (
            {sim.model.geom_name2id(g) for g in body.contact_geoms}
            for body in (env.robots[0].gripper, env.slider, env.button)
        )
        self._force = np.zeros(6)
        self._contact_force = mujoco.mj_contactForce
        self._read_position = mujoco.mj_fwdPosition
        self._new_data = mujoco.MjData
        self._model = model
        self._evidence.update(
            model={
                "button_name": env.button.joints[0], "slider_name": env.slider.joints[0],
                "button_axis": model.jnt_axis[bj].tolist(), "slider_axis": model.jnt_axis[sj].tolist(),
                "button_range_m": model.jnt_range[bj].tolist(), "slider_range_m": model.jnt_range[sj].tolist(),
                "button_qpos_address": self._button_addr, "slider_qpos_address": self._slider_addr,
                "button_stiffness_n_per_m": float(model.jnt_stiffness[bj]),
                "button_damping": float(model.dof_damping[bd]), "slider_damping": float(model.dof_damping[sd]),
                "slider_frictionloss": float(model.dof_frictionloss[sd]),
                "button_reference_m": float(model.qpos0[self._button_addr]),
                "button_world_origin_m": model.body_pos[model.jnt_bodyid[bj]].tolist(),
                "joint_types": model.jnt_type[[bj, sj]].tolist(),
                "joint_limited": [bool(value) for value in model.jnt_limited[[bj, sj]]],
                "control_timestep_s": env.control_timestep, "declared_model_timestep_s": env.model_timestep,
                "native_model_timestep_s": model.opt.timestep,
                "substeps_per_control": int(env.control_timestep / env.model_timestep),
                "native_integrator": int(model.opt.integrator),
            },
            initial=self._state(sim.data._data),
        )
        self._trace = (self._output / TRACE).open("x", encoding="utf-8")

    def step(self, action):
        if self._trace is None or self._evidence["errors"]:
            return self._env.step(action)
        sim = self._env.sim
        native_step = sim.step
        data = sim.data._data
        integrations = []

        def observe(*args, **kwargs):
            t0 = float(data.time)
            q0_slider, q0_button = float(data.qpos[self._slider_addr]), float(data.qpos[self._button_addr])
            result = native_step(*args, **kwargs)
            try:
                slide_touch, button_touch, contacts = self._contact_sets(data)
                normal_force = 0.0
                for contact in contacts:
                    self._contact_force(self._model, data, contact, self._force)
                    normal_force += float(self._force[0])
                integrations.append([
                    t0, float(data.time), q0_slider, q0_button,
                    float(data.qpos[self._slider_addr]), float(data.qpos[self._button_addr]),
                    slide_touch, button_touch, normal_force, float(data.site_xpos[self._hand_site, 2]),
                ])
            except (ValueError, AttributeError, IndexError, OSError) as exc:
                self._evidence["errors"].append(f"integration readback: {exc}")
            return result

        previous = vars(sim).get("step")
        sim.step = observe
        try:
            return self._env.step(action)
        finally:
            if previous is None:
                del sim.step
            else:
                sim.step = previous
            try:
                self._trace.write(json.dumps({"step": self._env.timestep, "integrations": integrations},
                                             allow_nan=False, separators=(",", ":")) + "\n")
                self._trace.flush()
            except (ValueError, OSError) as exc:
                self._evidence["errors"].append(f"integration trace: {exc}")

    def close(self):
        try:
            if self._trace is not None:
                self._trace.close()
                self._trace = None
                data = self._env.sim.data._data
                final = self._new_data(self._model)
                # Position-only evaluation on detached data synchronizes terminal contact
                # with final qpos. No native simulation state is written or advanced.
                final.qpos[:] = data.qpos
                final.mocap_pos[:] = data.mocap_pos
                final.mocap_quat[:] = data.mocap_quat
                final.eq_active[:] = data.eq_active
                final.time = data.time
                self._read_position(self._model, final)
                self._evidence["final"] = self._state(final)
        except (ValueError, AttributeError, IndexError, OSError) as exc:
            self._evidence["errors"].append(f"terminal readback: {exc}")
        finally:
            try:
                (self._output / NATIVE).write_text(json.dumps(self._evidence, allow_nan=False) + "\n", encoding="utf-8")
            finally:
                self._env.close()
