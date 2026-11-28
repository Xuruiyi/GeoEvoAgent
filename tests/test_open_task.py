from __future__ import annotations

import ast
from types import SimpleNamespace

import numpy as np

from cap_harness.runtime import _ProgramValidator
from geoevo import open_task
from geoevo.open_task_policy import POLICY_REVISION, source_for


def test_starting_program_is_shared_and_route_source_is_admissible():
    strong = source_for("strong", POLICY_REVISION)
    reference = source_for("reference", POLICY_REVISION)
    assert strong == open_task.compile_free(open_task.SHARED_FREE_SOURCE)
    assert "def regulated_control(" not in open_task.public_helpers()
    assert "def regulated_control(" in reference
    route = open_task.compile_route(
        open_task.INITIAL_QS["shallow"],
        open_task.INITIAL_US["feedback"],
        open_task.INITIAL_US["fallback"],
        q_name="shallow",
        low_name="feedback",
        high_name="fallback",
        threshold=0.005,
    )
    for source in (reference, strong, route):
        _ProgramValidator().visit(ast.parse(source))
        compile(source, "<bounded-lock-test>", "exec")


def test_native_button_guard_records_an_integrator_only_violation():
    model = SimpleNamespace(
        jnt_range=np.array([[0.0, open_task.BUTTON_LIMIT_M]]),
        jnt_stiffness=[450.0],
        joint_name2id=lambda name: 0,
        get_joint_qpos_addr=lambda name: 0,
    )

    class Sim:
        data = SimpleNamespace(qpos=[0.0])

        def step(self):
            self.data.qpos[0] = next(travel)

    sim = Sim()
    sim.model = model
    travel = iter([0.010, 0.016, 0.013, 0.012, 0.005, 0.003])
    native = SimpleNamespace(
        sim=sim,
        button=SimpleNamespace(joints=["spring"]),
        timestep=0,
        reset=lambda: None,
        endpoint=lambda: {
            "first_arm_recontact": None,
            "first_bearing_loss_step": None,
        },
        _check_success=lambda: True,
    )

    def control_step(action):
        native.timestep += 1
        sim.step()
        sim.step()
        sim.step()
        return action

    native.step = control_step
    host = open_task.BoundedLockEnvironment(native, 950.0, "negative")
    host.reset()
    assert model.jnt_stiffness[0] == 950.0
    host.step("press")
    assert sim.data.qpos[0] == 0.013
    host.step("release")
    assert sim.data.qpos[0] == 0.003
    score = host.endpoint()
    assert score["first_button_overtravel"] == (1, 2)
    assert score["button_integrator_samples"] == [(1, 1, 3, 0.016), (2, 4, 6, 0.012)]
    assert list(open_task.host_constraints(score)) == ["button_overtravel"]
    assert not host._check_success()
