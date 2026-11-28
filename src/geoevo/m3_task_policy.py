"""Public CaP programs for the slider and spring-button admission scene."""

from __future__ import annotations

from geoevo.r0 import LIFT, STROKE
from geoevo.slider_program import ENTRY

PUBLIC_API = """
Public task: Open the red slider, press the revealed blue button fully, then lift
clear. The exact button location and passive response are unknown until execution.

The shared driver closes the gripper and moves to the common pre-contact entry.
Then q(report) and u(report) run in one episode, or run_policy(report) runs a
free policy after the common entry. Return True for a completed function and
report an execution failure with fail(report, phase, message). Free policies can
reuse the helpers or write their own motions, history, probes and controls.

Public helpers and globals:
- get_observation("agentview") and get_observation("buttonview") return RGB,
  metric depth, camera intrinsics and robot-base camera pose, as well as
  the primary arm public state. The first is overhead; the second is oblique.
- move_to_joints(target, tolerance=0.01, max_steps=120) returns a typed result
  with ok, steps_executed, final_observation, terminated, truncated, error,
  final_errors and diagnostics.
- move(report, phase, target, tolerance=.015, max_steps=65) wraps a strict
  joint move and records failure. checked(report, phase, motion, contact=True)
  accepts a bounded joint-convergence residual only if a nonterminal public
  observation was returned, and records its residual.
- slider_top(observation) reads agentview and returns (front_x, center_y, top_z)
  in robot base or None. button_top(observation) reads buttonview and returns
  (center_x, center_y, top_z) or None.
- hand_xy(observation) returns end-effector x and y. hand_xyz(observation)
  returns base-frame x, y, z. Length units are meters.
- planar(report, phase, x, y, contact=False, clear=False) uses the shared
  horizontal push/clear arm geometry. pose_joints(x, y, z) returns Panda
  joints for a reachable Cartesian target in the same down-facing orientation.
- shared_open(report) uses public RGB-D to push the red slider, then lifts while
  retaining report["after_stroke"]. shared_press(report) binds the revealed
  blue cap, approaches from above, checks press progress, and lifts clear.
- report["before_q"], report["after_q"] and report["after_u"] can retain public
  observations. A q() may set report["response"] to a finite numeric public
  statistic. Without a custom statistic, the driver uses the change in the
  visible red slider front x. A route chooses low at response <= threshold.
- The public result is an episode record. Host success depends on actual
  opening, gripper contact and completed button travel after opening, and final
  clearance. Any shared timeout, step limit or public motion error remains in
  the scheduled denominator.
"""

SHARED_Q = """def q(report):
    return True
"""
SHARED_U = """def u(report):
    return shared_open(report) and shared_press(report)
"""
SHARED_FREE_SOURCE = """def run_policy(report):
    report["q_started"] = True
    report["after_q"] = report["before_q"]
    report["response"] = 0.0
    report["u_started"] = True
    return shared_open(report) and shared_press(report)
"""

INITIAL_QS = {
    "empty": SHARED_Q,
    "nudge": """def q(report):
    return planar(report, "q_nudge", 0.565, 0.0, contact=True)
""",
    "look": """def q(report):
    return planar(report, "q_look", 0.515, -0.025, clear=True)
""",
}
INITIAL_US = {
    "feedback": SHARED_U,
    "waypoints": """def u(report):
    return waypoint_open(report) and shared_press(report)
""",
}

_HELPERS = """
import math


def fail(report, phase, message):
    report["failed_phase"] = phase
    report["motion_error"] = message
    return False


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
    return fail(report, phase, str(motion.error))


def move(report, phase, target, tolerance=0.015, max_steps=65):
    return checked(report, phase, move_to_joints(target, tolerance=tolerance, max_steps=max_steps))


def hand_xyz(observation):
    position = observation.robot_state.end_effector_poses["primary"].position
    return tuple(float(value) for value in position)


def hand_xy(observation):
    return hand_xyz(observation)[:2]


def color_cloud(observation, channel, name="agentview"):
    camera = observation.cameras[name]
    rgb, depth, k = camera.rgb, camera.depth_m, camera.intrinsics
    dominant = rgb[:, :, channel]
    mask = (depth > 0) & (dominant > 1.5 * rgb[:, :, 1]) & (
        dominant > 1.5 * rgb[:, :, 2 - channel]
    )
    rows, columns = mask.nonzero()
    z = depth[rows, columns]
    x = (columns - k[0, 2]) * z / k[0, 0]
    y = (rows - k[1, 2]) * z / k[1, 1]
    t = camera.camera_pose.as_matrix()
    return [t[i, 0] * x + t[i, 1] * y + t[i, 2] * z + t[i, 3] for i in range(3)]


def slider_top(observation):
    x, y, z = color_cloud(observation, 0)
    top = (z >= 0.030) & (z <= 0.055)
    xs, ys = sorted(x[top].tolist()), sorted(y[top].tolist())
    if len(xs) < 8:
        return None
    return xs[int(0.90 * (len(xs) - 1))], (ys[0] + ys[-1]) / 2, float(z[top][0])


def largest_blue_component(rgb):
    red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    rows, columns = ((blue > 1.5 * green) & (blue > 1.5 * red)).nonzero()
    pending = set(zip(rows.tolist(), columns.tolist()))
    largest = []
    while pending:
        component = [pending.pop()]
        frontier = component[:]
        while frontier:
            row, column = frontier.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    neighbor = (row + dr, column + dc)
                    if neighbor in pending:
                        pending.remove(neighbor)
                        component.append(neighbor)
                        frontier.append(neighbor)
        if len(component) > len(largest):
            largest = component
    return largest


def button_top(observation):
    camera = observation.cameras["buttonview"]
    pixels = largest_blue_component(camera.rgb)
    k = camera.intrinsics
    t = camera.camera_pose.as_matrix()
    rays, top_heights = [], []
    for row, column in pixels:
        u, v = (column - k[0, 2]) / k[0, 0], (row - k[1, 2]) / k[1, 1]
        ray = tuple(t[i, 0] * u + t[i, 1] * v + t[i, 2] for i in range(3))
        depth = camera.depth_m[row, column]
        height = t[2, 3] + depth * ray[2]
        if depth > 0 and -0.115 <= height <= -0.045:
            top_heights.append(float(height))
        rays.append(ray)
    if len(top_heights) < 6:
        return None
    top_heights.sort()
    top_z = top_heights[int(0.85 * (len(top_heights) - 1))]
    # At the cap boundary, depth may come from the adjacent surface.
    # Project the same color region onto its measured top plane before taking XY.
    center = []
    for axis in (0, 1):
        points = sorted(t[axis, 3] + (top_z - t[2, 3]) * ray[axis] / ray[2] for ray in rays)
        center.append(float((points[len(points) // 2] + points[(len(points) - 1) // 2]) / 2))
    return center[0], center[1], top_z


def joints_for_xy(table, x, y):
    yaw = math.atan2(y, x)
    radius = min(table[-1][0], max(table[0][0], math.hypot(x, y)))
    for left, right in zip(table[:-1], table[1:]):
        if radius <= right[0]:
            f = (radius - left[0]) / (right[0] - left[0])
            a, b, c = [start + (end - start) * f for start, end in zip(left[1], right[1])]
            return (yaw, a, 0.0, b, 0.0, c, 0.785398 + yaw)


def pose_joints(x, y, z):
    # Panda's two-link planar chain with joint 3 and 5 at zero and the wrist
    # held at the legacy slider-approach pitch. The wrist offsets are the
    # link 7 and gripper site displacements in the public Panda geometry.
    pitch = 0.127
    radial = math.hypot(x, y) - (0.088 * math.cos(pitch) + 0.2035 * math.sin(pitch))
    height = z - (0.333 + 0.088 * math.sin(pitch) - 0.2035 * math.cos(pitch))
    upper = math.hypot(0.316, 0.0825)
    lower = math.hypot(0.384, 0.0825)
    cosine = (radial * radial + height * height - upper * upper - lower * lower)
    bend = math.acos(cosine / (2 * upper * lower))
    shoulder = math.atan2(radial, height) - math.atan2(
        lower * math.sin(bend), upper + lower * math.cos(bend)
    )
    q2 = shoulder - math.atan2(0.0825, 0.316)
    q4 = -bend - math.atan2(0.0825, 0.316) - math.atan2(0.0825, 0.384)
    q6 = q2 - q4 + pitch
    return (math.atan2(y, x), q2, 0.0, q4, 0.0, q6, 0.785398)


def planar(report, phase, x, y, *, contact=False, clear=False):
    target = joints_for_xy(lift_table if clear else stroke_table, x, y)
    motion = move_to_joints(
        target, tolerance=0.020 if contact else 0.015, max_steps=44 if contact else 65
    )
    return checked(report, phase, motion, contact=contact)


def push_feedback(report, observation, start_front):
    target = hand_xy(observation)[0]
    last_front = start_front
    for attempt in range(7):
        top = slider_top(observation)
        if top is not None:
            last_front = top[0]
            if last_front - start_front >= 0.089:
                return True
        if target >= 0.669:
            break
        measured = hand_xy(observation)[0]
        target = min(0.67, max(last_front - 0.065, measured + 0.028, target + 0.020))
        if not planar(report, "u_feedback_open", target, 0.0, contact=True):
            return False
        observation = get_observation("agentview")
    return True


def prepare_open(report):
    observation = get_observation("agentview")
    if hand_xyz(observation)[2] > 0.055:
        if not planar(report, "u_approach", 0.49, 0.0):
            return None
        observation = get_observation("agentview")
    return observation


def lift_after_open(report):
    observation = get_observation(("agentview", "buttonview"))
    report["after_stroke"] = observation
    x, y = hand_xy(observation)
    return planar(report, "u_slider_clear", x, y, clear=True)


def shared_open(report):
    first = slider_top(report["before_q"])
    if first is None:
        return fail(report, "u_slider_binding", "invalid_public_slider_depth")
    observation = prepare_open(report)
    return (
        observation is not None
        and push_feedback(report, observation, first[0])
        and lift_after_open(report)
    )


def waypoint_open(report):
    observation = prepare_open(report)
    if observation is None:
        return False
    for x in (0.585, 0.655):
        if x > hand_xy(observation)[0] + 0.012:
            if not planar(report, "u_waypoint_open", x, 0.0, contact=True):
                return False
            observation = get_observation("agentview")
    return lift_after_open(report)


def approach_button(report):
    top = button_top(get_observation("buttonview"))
    if top is None:
        top = button_top(report["after_stroke"])
    if top is None:
        return fail(report, "u_button_binding", "invalid_public_button_depth")
    report["policy_diagnostics"]["button_target_m"] = top
    x, y, z = top
    if not planar(report, "u_button_hover", x, y, clear=True):
        return None
    if not move(report, "u_button_approach", pose_joints(x, y, z + 0.035)):
        return None
    return top


def press_at(report, top, depth, *, tolerance=0.015, max_steps=44):
    x, y, z = top
    motion = move_to_joints(
        pose_joints(x, y, z - depth), tolerance=tolerance, max_steps=max_steps
    )
    return checked(report, "u_button_press", motion, contact=True)


def press_deep(report, top):
    return press_at(report, top, 0.032, tolerance=0.009, max_steps=55)


def lift_after_press(report, top):
    target = joints_for_xy(lift_table, top[0], top[1])
    return move(report, "u_button_clear", target, max_steps=112)


def shared_press(report):
    top = approach_button(report)
    if not top or not press_at(report, top, 0.012):
        return False
    pressed = button_top(get_observation("buttonview"))
    travel = None if pressed is None else top[2] - pressed[2]
    report["policy_diagnostics"]["first_press_visible_travel_m"] = travel
    # If the hand obscures the cap, allow one bounded deeper contact command.
    if travel is None or travel < 0.010:
        if not press_deep(report, top):
            return False
    return lift_after_press(report, top)
"""

_MAIN = """
result = {
    "task_context": get_task_context(),
    "q_started": False,
    "u_started": False,
    "policy_diagnostics": {"tracking_residuals": []},
}
if checked(result, "close_gripper", close_gripper()) and move(
    result, "prefix", entry, max_steps=85
):
    result["before_q"] = get_observation("agentview")
    if not run_policy(result) and "failed_phase" not in result:
        fail(result, "policy", "policy_returned_failure")
    result["after_u"] = get_observation("agentview")
"""

_ROUTER = """
def run_policy(report):
    report["q_started"] = True
    report["selected_q"] = q_name
    q_ok = q(report)
    report["after_q"] = get_observation("agentview")
    if not q_ok:
        return False
    if "response" not in report:
        before, after = slider_top(report["before_q"]), slider_top(report["after_q"])
        report["response"] = None if before is None or after is None else after[0] - before[0]
    reading = report["response"]
    if threshold is not None and (reading is None or not math.isfinite(reading)):
        return fail(report, "q_readout", "invalid_public_route_response")
    report["u_started"] = True
    if threshold is not None and reading > threshold:
        report["selected_u"] = high_name
        return u_high(report)
    report["selected_u"] = low_name
    return u_low(report)
"""


def public_helpers() -> str:
    """Return the exact unprivileged helpers offered to all comparison arms."""
    return f"entry = {ENTRY!r}\nstroke_table = {STROKE!r}\nlift_table = {LIFT!r}\n" + _HELPERS


def compile_free(source: str) -> str:
    """Add the shared entry and public helpers to a free run_policy function."""
    return "\n".join((public_helpers(), source, _MAIN))


def compile_route(
    q_source: str,
    low_source: str,
    high_source: str | None = None,
    *,
    q_name: str,
    low_name: str,
    high_name: str | None = None,
    threshold: float | None = None,
) -> str:
    """Compile a constant control or a one-threshold public observation route."""
    split = high_source is not None
    if split != (high_name is not None) or split != (threshold is not None):
        raise ValueError("a split requires its high control, name and threshold")
    settings = (
        f"q_name = {q_name!r}\nlow_name = {low_name!r}\n"
        f"high_name = {high_name!r}\nthreshold = {threshold!r}\n"
    )
    controls = low_source + "\nu_low = u\n"
    if high_source is not None:
        controls += high_source + "\nu_high = u\n"
    return compile_free("\n".join((settings, q_source, controls, _ROUTER)))


def compile_pair(q_source: str, u_source: str, *, q_name: str, u_name: str) -> str:
    """Compile one public trial and its successor control."""
    return compile_route(q_source, u_source, q_name=q_name, low_name=u_name)


def hand_upper_source() -> str:
    """Compile a development reference that performs a physically deeper press."""
    reference = """def u(report):
    if not shared_open(report):
        return False
    top = approach_button(report)
    return bool(top and press_deep(report, top) and lift_after_press(report, top))
"""
    return compile_pair(SHARED_Q, reference, q_name="empty", u_name="hand-upper")
