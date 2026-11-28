"""Read back the archived deep button decisions without starting a worker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scipy.spatial.transform import Rotation

from geoevo import button_qualification as qualification
from geoevo import button_qualification_score as scoring
from geoevo.decision_window_b3_score import CONTROL_S, NATIVE, TRACE
from geoevo.m3_supplement import read


def _pad_projection(p_m, rotation, opening):
    # Panda pad box geometry in the public grip-site frame (panda_gripper.xml).
    # Opposing pads move symmetrically in this diagnostic projection.
    rx, ry, rz = rotation[2]
    return (p_m + abs(rx) * (.0075 + .04 * opening) + abs(ry) * .008
            + abs(rz) * .008 + rz * .0036)


def _read_run(root, row):
    run = root / row["run"]
    calls = scoring._calls(run)
    integrations = scoring._jsonl(run / TRACE)
    diagnosis = []
    native = read(run / NATIVE)
    public_top = read(run / "pair.json")["public_policy_diagnostics"]["button_target_m"]
    native_top = native["model"]["button_world_origin_m"][2] + .005
    for sample in row["timing"]:
        if sample["phase"] != "press":
            continue
        observation = read(run / "trace/calls" / sample["metrology_call"] / "output.json")
        state = observation["robot_state"]
        position = state["end_effector_poses"]["primary"]
        rotation = Rotation.from_quat(position["quaternion_wxyz"]["$array_inline"], scalar_first=True).as_matrix()
        opening = state["gripper_positions"]["primary"]
        end = round(sample["sample_sim_s"] / CONTROL_S)
        previous = next(item for item in reversed(calls[:sample["available"]["call"] - 1])
                        if item["tool"] == "move_to_joints")
        start = round(previous["start"]["simulator_time_s"] / CONTROL_S)
        segment = [record for action in integrations[start:end] for record in action["integrations"]]
        first, last = segment[0], segment[-1]
        if not scoring.v6._clock(sample["sample_sim_s"], last[1]):
            raise ValueError("Press input does not have the archived integration boundary")
        measured = sample["native_travel_m"]
        predicted = sample["estimate_m"]
        pad = _pad_projection(sample["p_m"], rotation, opening)
        diagnosis.append({
            "depth_m": sample["command_depth_m"], "old_estimate_m": predicted, "native_travel_m": measured,
            "estimate_error_m": predicted - measured, "hand_proxy_m": sample["p_m"],
            "symmetric_pad_projection_m": pad, "symmetric_pad_projection_error_m": pad - measured,
            "public_lateral_residual_m": [sample["hand_m"][axis] - public_top[axis] for axis in (0, 1)],
            "public_top_z_m": public_top[2], "native_top_world_z_m": native_top,
            "gripper_open_fraction": opening, "public_joint2_velocity_rad_s": sample["joint2_velocity_rad_s"],
            "segment_command_call": previous["path"].name, "segment_steps": end - start,
            "segment_start_travel_m": first[3], "segment_peak_m": max(item[5] for item in segment),
            "segment_terminal_velocity_m_s": (last[5] - last[3]) / (last[1] - last[0]),
            "native_contact_normal_force_n": last[8],
            "visible_top_by_view": {camera: top is not None for camera, top in sample["camera_tops_m"].items()},
            "selection": sample["next"], "sample": sample["sampling"], "available": sample["available"],
            "submission": sample["submission"], "consumption": sample["consumption"],
            "downward_stop": sample["downward_stop"],
        })
    return {"slot": row["slot"], "run_id": row["run_id"], "condition": row["condition"],
            "terminal_status": row["status"], "samples": diagnosis}


def readback(root: Path) -> dict:
    archive = qualification.report(root)
    decision = archive["decisions"]["calibration"]
    if decision.get("estimate_source") != qualification.policy.PUBLIC_PROXY:
        raise ValueError("Deep diagnosis requires the original hand-velocity calibration")
    runs = [_read_run(root, row) for row in archive["stages"]["calibration"]["rows"]]
    hard = [run for run in runs if run["condition"] == "button-high"]
    opposed = []
    for depth in sorted({sample["depth_m"] for run in hard for sample in run["samples"]}):
        at_depth = [sample for run in hard for sample in run["samples"] if sample["depth_m"] == depth]
        if len(at_depth) == 2:
            first, second = at_depth
            delta_p = first["old_estimate_m"] - second["old_estimate_m"]
            delta_truth = first["native_travel_m"] - second["native_travel_m"]
            if delta_p * delta_truth < 0:
                opposed.append({"depth_m": depth, "estimate_delta_m": delta_p, "truth_delta_m": delta_truth})
    visible = sum(any(sample["visible_top_by_view"].values()) for run in runs for sample in run["samples"])
    return {
        "evidence_class": "historical_native_readback",
        "registration": archive["registration_id"], "native_run_ids": [run["run_id"] for run in runs],
        "historical_max_error_m": decision["e_m"], "historical_braking_m": decision["b_m"],
        "historical_action_linked_windows": decision["action_linked_stop_windows"],
        "hard_inverse_order": opposed, "hard_slot_order": [run["slot"] for run in hard],
        "contact_decisions_with_visible_top": visible,
        "diagnostic_needed": bool(len(hard) == 2 and opposed and visible == 0
                                  and decision["status"] == "failed" and not decision["action_linked_stop_windows"]),
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(readback(args.archive.resolve()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
