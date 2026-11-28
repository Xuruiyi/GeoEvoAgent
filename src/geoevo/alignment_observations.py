"""Public work orders and calibrated RGB-D measurements for contact alignment."""

from __future__ import annotations

import inspect
import math

CAMERA = "agentview"
GOALS = ("alignment_source", "alignment_position", "alignment_yaw")
CONTEXTS = ("negative", "positive")
CONTROL_HZ = 20
STABLE_STEPS = 4
POSITION_READOUT_MARGIN_M = 0.007
YAW_READOUT_MARGIN_RAD = 0.065
POSITION_EFFECT_FLOOR_M = 0.012
YAW_EFFECT_FLOOR_RAD = 0.09
DATUM_MARK_SPAN_M = 0.142
DATUM_OFFSET_M = 0.097
TIP_SPAN_M = 0.100
HALF_M = (0.065, 0.017, 0.023)
WORKORDERS = {
    goal: {
        "goal": goal,
        "position_tolerance_m": position,
        "yaw_tolerance_rad": yaw,
        "requires_transfer": transfer,
        "stable_steps": STABLE_STEPS,
    }
    for goal, position, yaw, transfer in (
        (GOALS[0], 0.052, 0.60, False),
        (GOALS[1], 0.018, 0.60, True),
        (GOALS[2], 0.052, 0.14, True),
    )
}


def signed_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def marker_center(mask, depth_m, intrinsics, matrix, minimum_pixels):
    rows, columns = (mask & (depth_m > 0)).nonzero()
    if len(rows) < minimum_pixels:
        return None
    depth = depth_m[rows, columns]
    x = (columns - intrinsics[0, 2]) * depth / intrinsics[0, 0]
    y = (rows - intrinsics[1, 2]) * depth / intrinsics[1, 1]
    wx = matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2] * depth + matrix[0, 3]
    wy = matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2] * depth + matrix[1, 3]
    wz = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2] * depth + matrix[2, 3]
    heights = sorted(wz.tolist())
    top = heights[int(0.8 * (len(heights) - 1))]
    on_top = abs(wz - top) <= .005
    xs = wx[on_top].tolist()
    ys = wy[on_top].tolist()
    if len(xs) < minimum_pixels // 2:
        return None
    return (float(sum(xs) / len(xs)), float(sum(ys) / len(ys)), float(top))


def read_camera(rgb, depth_m, intrinsics, camera_pose_matrix, *, frame, timestamp_s):
    """Read directed fiducials relative to a visible fixture in the robot base frame."""
    r = rgb[:, :, 0].astype(float)
    g = rgb[:, :, 1].astype(float)
    b = rgb[:, :, 2].astype(float)
    masks = (
        (r > 75) & (r > 1.65 * g) & (r > 1.65 * b),
        (g > 75) & (g > 1.65 * r) & (g > 1.65 * b),
        (r > 75) & (g > 75) & (r > 1.65 * b) & (g > 1.65 * b)
        & (r < 1.45 * g) & (g < 1.45 * r),
        (r > 75) & (b > 75) & (r > 1.65 * g) & (b > 1.65 * g)
        & (r < 1.45 * b) & (b < 1.45 * r),
        (b > 75) & (b > 1.65 * r) & (b > 1.65 * g),
    )
    red, green, yellow, magenta, receiver = (
        marker_center(mask, depth_m, intrinsics, camera_pose_matrix, pixels)
        for mask, pixels in zip(masks, (4, 4, 5, 5, 10))
    )
    readout = {
        "valid": False, "timestamp_s": timestamp_s, "frame": frame, "status": "missing_marker",
        "context": None, "position_error_m": None, "yaw_error_rad": None, "center_m": None,
        "datum_m": None, "datum_yaw_rad": None, "receiver_m": receiver,
        "tip_m": (red, green), "datum_markers_m": (yellow, magenta), "grasp_ready": False,
    }
    if yellow is None or magenta is None:
        return readout
    datum_span = math.dist(yellow[:2], magenta[:2])
    if abs(datum_span - DATUM_MARK_SPAN_M) > .018:
        readout["status"] = "invalid_datum_span"
        return readout
    angle = math.atan2(magenta[1] - yellow[1], magenta[0] - yellow[0])
    datum = (
        (yellow[0] + magenta[0]) / 2 - DATUM_OFFSET_M * math.sin(angle),
        (yellow[1] + magenta[1]) / 2 + DATUM_OFFSET_M * math.cos(angle),
        (yellow[2] + magenta[2]) / 2,
    )
    readout.update(datum_m=datum, datum_yaw_rad=angle)
    if red is None or green is None:
        return readout
    tip_span = math.dist(red, green)
    if abs(tip_span - TIP_SPAN_M) > .024:
        readout["status"] = "invalid_tip_span"
        return readout
    center = tuple((a + b) / 2 for a, b in zip(red, green))
    yaw_error = signed_angle(math.atan2(green[1] - red[1], green[0] - red[0]) - angle)
    height = center[2] - datum[2]
    ready = .031 <= height <= .060 and abs(green[2] - red[2]) <= .014
    readout.update(
        valid=True, status="valid", context="negative" if yaw_error < 0 else "positive",
        center_m=center, position_error_m=math.dist(center[:2], datum[:2]),
        yaw_error_rad=yaw_error, grasp_ready=ready,
    )
    return readout


def read_alignment(observation):
    camera = observation.cameras[CAMERA]
    return read_camera(
        camera.rgb, camera.depth_m, camera.intrinsics, camera.camera_pose.as_matrix(),
        frame=observation.robot_state.base_frame, timestamp_s=observation.timestamp_s,
    )


def public_source():
    """Embed these exact public functions into the standalone CaP program."""
    constants = (
        f"CAMERA = {CAMERA!r}\nDATUM_MARK_SPAN_M = {DATUM_MARK_SPAN_M!r}\n"
        f"DATUM_OFFSET_M = {DATUM_OFFSET_M!r}\nTIP_SPAN_M = {TIP_SPAN_M!r}\n"
    )
    return constants + "\n".join(
        inspect.getsource(function) for function in (signed_angle, marker_center, read_camera, read_alignment)
    )
