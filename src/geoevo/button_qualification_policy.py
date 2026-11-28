"""Frozen public CaP programs for the dual-stiffness button qualification."""

from inspect import getsource
import math

from geoevo import m3_task_policy as v6

PROGRAMS = ("I", "C", "short", "long")
CALIBRATOR = "calibrator"
CAMERAS = ("buttonview", "agentview")
SAMPLE_LIMIT = 20
PUBLIC_SNAPSHOTS = ("before_q", *(f"button_sample_{index}" for index in range(SAMPLE_LIMIT)))
PUBLIC_PROXY = "hand-velocity-depth-v1"
SIDE_CAMERA = "buttonside"
SIDE_CAP = "public-cap-side-v1"
STOP_PROXY = "hand-velocity-depth-segmented-v2"
STOP_ESTIMATORS = (SIDE_CAP, STOP_PROXY)
STOP_CAMERAS = (*CAMERAS, SIDE_CAMERA)
DIAGNOSTIC_PROGRAMS = ("side", "hand")
DIAGNOSTIC_ESTIMATORS = dict(zip(DIAGNOSTIC_PROGRAMS, STOP_ESTIMATORS, strict=True))
STOP_DEPTHS_M = (.004, .008, .009, .011, .014, .017, .020, .023, .026, .029, .032)
STOP_RELEASE_M = .0115


def proxy_travel(p_m, command_depth_m, joint2_velocity_rad_s):
    """Estimate travel from one public hand state and its completed press."""
    values = (p_m, command_depth_m, joint2_velocity_rad_s)
    if any(value is None or not math.isfinite(value) for value in values):
        return None
    # Coefficients in metres and seconds. The nominal depth and joint velocity
    # account for tracking during contact with different spring responses.
    return max(0.0, 1.412 * p_m - .272 * command_depth_m + .154 * joint2_velocity_rad_s + .002829)


def side_cap_bottom(rgb, depth_m, k, transform):
    """Measure the visible blue side's lower edge in the robot base frame."""
    blue = rgb[:, :, 2]
    mask = (blue > 1.5 * rgb[:, :, 0]) & (blue > 1.5 * rgb[:, :, 1]) & (depth_m > 0)
    rows, columns = mask.nonzero()
    depth = depth_m[rows, columns]
    u = (columns + 0.5 - k[0, 2]) / k[0, 0]
    v = (rows + 0.5 - k[1, 2]) / k[1, 1]
    # Keep the exposed cap band above the table. An absent lower edge must
    # remain missing rather than being filled from the hand's position.
    yz = [
        transform[axis, 3] + depth * (transform[axis, 0] * u + transform[axis, 1] * v + transform[axis, 2])
        for axis in (1, 2)
    ]
    bottoms = {}
    for column, y, z in zip(columns.tolist(), yz[0].tolist(), yz[1].tolist()):
        if -0.036 <= y <= 0.036 and -0.108 <= z <= -0.065:
            bottoms.setdefault(column, []).append(z)
    edges = sorted(min(heights) for heights in bottoms.values() if len(heights) >= 2)
    return (edges[len(edges) // 2] if len(edges) >= 6 else None), len(edges)


CALIBRATION_DEPTHS_M = (.004, .008, .010, .012, .015, .018, .021, .024, .027, .030, .032)
CALIBRATION_RELEASE_M = .011

_SEGMENTED = '''
def visible_top(observation, camera):
    # Reuse the original blue connected-component and calibrated projection.
    return button_top_view(observation.cameras[camera])


def button_sample(report, phase, reference):
    observation = get_observation(("buttonview", "agentview"))
    views = {name: visible_top(observation, name) for name in ("buttonview", "agentview")}
    hand = hand_xyz(observation)
    estimates = {
        name: (None if top is None or reference[name] is None
               else reference[name][2] - top[2])
        for name, top in views.items()
    }
    selected = None
    for name in ("agentview", "buttonview"):
        if estimates[name] is not None:
            selected = name
    reference_top = reference["buttonview"] or reference["agentview"]
    samples = report["policy_diagnostics"]["button_samples"]
    report["button_sample_" + str(len(samples))] = observation
    samples.append({
        "phase": phase,
        "camera_tops_m": views,
        "camera_estimates_m": estimates,
        "selected_camera": selected,
        "sample_sim_s": observation.cameras[selected or "buttonview"].timestamp_s,
        "estimate_m": estimates[selected] if selected is not None else None,
        "p_m": None if reference_top is None else reference_top[2] - hand[2],
        "hand_m": hand,
    })
    return views, samples[-1]


def segmented_approach(report):
    empty_reference = {"buttonview": None, "agentview": None}
    reference, record = button_sample(report, "reference", empty_reference)
    if mode == "calibrator":
        button_sample(report, "reference-repeat", empty_reference)
    top = reference["buttonview"] or reference["agentview"]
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
    return top, reference


def release(report, top, sample, label):
    sample["next"] = label
    return lift_after_press(report, top)


def calibration_press(report, top, reference):
    # These four depths and the release endpoint are fixed before calibration.
    views, record = button_sample(report, "prepress", reference)
    for depth in (0.004, 0.008, 0.010, 0.012):
        record["next"] = "press"
        cap = 36 if depth == 0.004 else 12
        if not press_at(report, top, depth, tolerance=0.009, max_steps=cap):
            return False
        views, record = button_sample(report, "press", reference)
    button_sample(report, "press-repeat", reference)
    return release(report, top, record, "release")


def feedback_press(report, top, reference):
    depth = 0.012 if mode == "C" else increment
    rebound = False
    previous = None
    for segment in range(16):
        initial_c = mode == "C" and segment == 0
        cap = 44 if initial_c else 40 if segment == 0 else 10
        tolerance = 0.015 if initial_c else 0.009
        if not press_at(report, top, depth, tolerance=tolerance, max_steps=cap):
            return False
        views, record = button_sample(report, "press", reference)
        estimate = record["estimate_m"]
        if estimate is None and mode == "C" and segment == 0 and record["p_m"] is not None:
            # A larger publicly observed downward response calls for a retreat.
            # This branch uses p only to choose motion, never as measured travel.
            if record["p_m"] < 0.0032:
                record["next"] = "press-short"
                depth = 0.014
                continue
        if estimate is None:
            if rebound:
                return release(report, top, record, "release-blind")
            record["next"] = "rebind"
            rebound = True
            x, y, z = top
            if not move(report, "u_button_rebind", pose_joints(x, y, z + 0.008), max_steps=28):
                return False
            views, record = button_sample(report, "rebind", reference)
            rebound_top = views["buttonview"] or views["agentview"]
            if rebound_top is None:
                return release(report, top, record, "release-blind")
            top = rebound_top[0], rebound_top[1], top[2]
            depth = max(increment, depth - 0.002)
            record["next"] = "press-rebound"
            continue
        if estimate - measurement_error >= 0.009 or estimate + measurement_error + braking >= 0.015:
            return release(report, top, record, "release")
        if depth >= 0.032 or segment == 15:
            return release(report, top, record, "release-cap")
        step = increment
        if mode == "C" and previous is not None and estimate > previous:
            slope = (estimate - previous) / max(prior_step, 0.001)
            remaining = 0.009 + measurement_error - estimate
            step = min(increment, max(0.001, remaining / max(slope, 0.25)))
        previous, prior_step = estimate, step
        depth = min(0.032, depth + step)
        record["next"] = "press"
    return False


def u(report):
    report["policy_diagnostics"]["button_samples"] = []
    if not waypoint_open(report):
        return False
    approach = segmented_approach(report)
    if approach is None:
        return False
    top, reference = approach
    if mode == "calibrator":
        return calibration_press(report, top, reference)
    return feedback_press(report, top, reference)
'''


_PROXY_SAMPLE = '''
    if phase in ("press", "press-repeat"):
        state = observation.robot_state
        velocity = float(state.joint_velocities["primary"][1])
        time_s = state.timestamp_s
        if not math.isclose(time_s, observation.cameras["buttonview"].timestamp_s, rel_tol=0.0, abs_tol=1e-8):
            velocity = None
        record = samples[-1]
        record["estimate_m"] = proxy_travel(record["p_m"], command_depth, velocity)
        record["selected_camera"] = None
        record["sample_sim_s"] = time_s
        record["estimate_source"] = "hand-velocity-depth-v1"
        record["joint2_velocity_rad_s"] = velocity
        record["command_depth_m"] = command_depth
    else:
        record = samples[-1]
        record["estimate_m"] = None
        record["selected_camera"] = None
'''

_PROXY_PRESS = '''
def calibration_press(report, top, reference):
    views, record = button_sample(report, "prepress", reference)
    for depth in calibration_depths:
        record["next"] = "press"
        if not press_at(report, top, depth, tolerance=0.009, max_steps=36 if depth == 0.004 else 12):
            return False
        views, record = button_sample(report, "press", reference, depth)
        estimate = record["estimate_m"]
        if estimate is None or estimate >= calibration_release:
            break
    button_sample(report, "press-repeat", reference, depth)
    return release(report, top, record, "release")


def feedback_press(report, top, reference):
    depth = 0.004
    rebound = False
    previous = None
    prior_step = increment
    for segment in range(16):
        did_press = press_at(report, top, depth, tolerance=0.009, max_steps=36 if segment == 0 else 12)
        if not did_press:
            return False
        views, record = button_sample(report, "press", reference, depth)
        estimate = record["estimate_m"]
        if estimate is None:
            if rebound:
                return release(report, top, record, "release-blind")
            record["next"] = "rebind"
            rebound = True
            x, y, z = top
            if not move(report, "u_button_rebind", pose_joints(x, y, z + 0.008), max_steps=28):
                return False
            views, record = button_sample(report, "rebind", reference)
            rebound_top = views["buttonview"] or views["agentview"]
            if rebound_top is None:
                return release(report, top, record, "release-blind")
            top = rebound_top[0], rebound_top[1], top[2]
            depth = max(0.004, depth - 0.002)
            previous = None
            record["next"] = "press-rebound"
            continue
        if estimate - measurement_error >= 0.009 or estimate + measurement_error + braking >= 0.015:
            return release(report, top, record, "release")
        if depth >= 0.032 or segment == 15:
            return release(report, top, record, "release-cap")
        step = increment
        if mode == "C" and previous is not None and estimate > previous:
            slope = (estimate - previous) / max(prior_step, 0.001)
            remaining = 0.009 + measurement_error - estimate
            step = min(increment, max(0.001, remaining / max(slope, 0.25)))
        previous, prior_step = estimate, step
        depth = min(0.032, depth + step)
        record["next"] = "press"
    return False


'''


def _proxy_program() -> str:
    segmented = _SEGMENTED.replace("phase, reference):", "phase, reference, command_depth=None):", 1)
    segmented = segmented.replace('    return views, samples[-1]\n', _PROXY_SAMPLE + '    return views, samples[-1]\n', 1)
    prefix, press = segmented.split("def calibration_press", 1)
    _, driver = press.split("def u(report):", 1)
    return getsource(proxy_travel) + prefix + _PROXY_PRESS + "def u(report):" + driver


_STOP_SAMPLE = '''
    state = observation.robot_state
    side_camera = observation.cameras["buttonside"]
    stamp = state.timestamp_s
    synchronized = all(math.isclose(stamp, camera.timestamp_s, rel_tol=0.0, abs_tol=1e-8)
                       for camera in observation.cameras.values())
    edge, width = side_cap_bottom(side_camera.rgb, side_camera.depth_m, side_camera.intrinsics,
                                  side_camera.camera_pose.as_matrix())
    anchor = reference.get("side_edge_z_m")
    if phase == "reference" and synchronized:
        reference["side_edge_z_m"] = edge
    record = samples[-1]
    record["sample_sim_s"] = stamp
    record["selected_camera"] = None
    record["side_edge_z_m"] = edge
    record["side_edge_columns"] = width
    record["side_reference_z_m"] = anchor
    record["estimate_m"] = None
    if phase in ("press", "press-repeat"):
        record["estimate_source"] = stop_estimator
        record["command_depth_m"] = command_depth
        velocity = float(state.joint_velocities["primary"][1]) if synchronized else None
        record["joint2_velocity_rad_s"] = velocity
        if synchronized and stop_estimator == "public-cap-side-v1" and edge is not None and anchor is not None:
            record["estimate_m"] = max(0.0, anchor - edge)
            record["selected_camera"] = "buttonside"
        elif stop_estimator == "hand-velocity-depth-segmented-v2":
            record["estimate_m"] = proxy_travel(record["p_m"], command_depth, velocity)
'''

_STOP_PRESS = '''
def release(report, top, sample, label):
    sample["next"] = label
    return lift_after_press(report, top)


def calibration_press(report, top, reference):
    views, record = button_sample(report, "prepress", reference)
    for depth in calibration_depths:
        record["next"] = "press"
        if not press_at(report, top, depth, tolerance=0.009, max_steps=36 if depth == 0.004 else 10):
            return False
        views, record = button_sample(report, "press", reference, depth)
        estimate = record["estimate_m"]
        if estimate is None:
            return release(report, top, record, "release-blind")
        if estimate >= calibration_release:
            button_sample(report, "press-repeat", reference, depth)
            return release(report, top, record, "release")
    return release(report, top, record, "release-cap")
'''


def _stop_program(*, retain_side_reference: bool) -> str:
    segmented = _SEGMENTED.replace("phase, reference):", "phase, reference, command_depth=None):", 1)
    segmented = segmented.replace('get_observation(("buttonview", "agentview"))',
                                  'get_observation(("buttonview", "agentview", "buttonside"))', 1)
    segmented = segmented.replace('    return views, samples[-1]\n', _STOP_SAMPLE + '    return views, samples[-1]\n', 1)
    if retain_side_reference:
        binding = '    reference, record = button_sample(report, "reference", empty_reference)\n'
        segmented = segmented.replace(
            binding, binding + '    reference = {**reference, "side_edge_z_m": empty_reference.get("side_edge_z_m")}\n', 1,
        )
    prefix = segmented.split("def release", 1)[0]
    _, driver = segmented.split("def u(report):", 1)
    feedback = "def feedback_press" + _PROXY_PRESS.split("def feedback_press", 1)[1]
    return getsource(side_cap_bottom) + getsource(proxy_travel) + prefix + _STOP_PRESS + feedback + "def u(report):" + driver


def initial_source() -> str:
    return v6.compile_pair(v6.INITIAL_QS["nudge"], v6.INITIAL_US["waypoints"],
                           q_name="nudge", u_name="waypoints")


def source_for(program: str, *, e_m: float = 0., b_m: float = 0., estimator: str | None = None) -> str:
    if program == "I":
        return initial_source()
    if program in DIAGNOSTIC_ESTIMATORS:
        estimator = DIAGNOSTIC_ESTIMATORS[program]
    mode = CALIBRATOR if program in DIAGNOSTIC_PROGRAMS else program
    increment = {CALIBRATOR: .002, "C": .004, "short": .002, "long": .004}[mode]
    settings = (
        f"mode = {mode!r}\nincrement = {increment!r}\n"
        f"measurement_error = {e_m!r}\nbraking = {b_m!r}\n"
    )
    program_text = _SEGMENTED
    if estimator == PUBLIC_PROXY:
        settings += f"calibration_depths = {CALIBRATION_DEPTHS_M!r}\ncalibration_release = {CALIBRATION_RELEASE_M!r}\n"
        program_text = _proxy_program()
    if estimator in STOP_ESTIMATORS:
        settings += (f"calibration_depths = {STOP_DEPTHS_M!r}\ncalibration_release = {STOP_RELEASE_M!r}\n"
                     f"stop_estimator = {estimator!r}\n")
        program_text = _stop_program(retain_side_reference=estimator == SIDE_CAP)
    sources = v6.compile_pair(v6.INITIAL_QS["nudge"], settings + program_text,
                              q_name="nudge", u_name=program)
    # Lift the original single-view projection to the two existing public views.
    anchor = 'def button_top(observation):\n    camera = observation.cameras["buttonview"]\n'
    return sources.replace(anchor, 'def button_top(observation):\n'
                           '    return button_top_view(observation.cameras["buttonview"])\n\n\n'
                           'def button_top_view(camera):\n', 1)
