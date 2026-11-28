"""Recompute offline support for the frozen button proxy from batch-four runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geoevo import button_qualification as qualification
from geoevo import button_qualification_policy as policy
from geoevo import button_qualification_score as scoring
from geoevo.decision_window_b3_score import LIMIT_M, PRESS_M, _clock
from geoevo.m3_supplement import read

DEVELOPMENT_DEPTHS_M = (.004, .008, .010, .012)


def _samples(root: Path, rows: list[dict]) -> list[dict]:
    result = []
    for row in rows:
        run = root / row["run"]
        part = [sample for sample in row["timing"] if sample["phase"] == "press"]
        for sample, depth in zip(part, DEVELOPMENT_DEPTHS_M, strict=True):
            raw = read(run / "trace/calls" / sample["metrology_call"] / "output.json")
            robot = raw["robot_state"]
            velocity = robot["joint_velocities"]["primary"]["$array_inline"][1]
            synchronized = all(_clock(robot["timestamp_s"], item["timestamp_s"])
                               for item in raw["cameras"].values())
            estimate = policy.proxy_travel(sample["p_m"], depth, velocity)
            result.append({"slot": row["slot"], "seed": row["seed"], "condition": row["condition"],
                           "run_id": row["run_id"], "native_travel_m": sample["native_travel_m"],
                           "p_m": sample["p_m"], "command_depth_m": depth, "joint2_velocity_rad_s": velocity,
                           "proxy_m": estimate, "camera_tops_m": sample["camera_tops_m"],
                           "same_time": synchronized, "sample_sim_s": sample["sample_sim_s"],
                           "in_contact": sample["native_button_touch"], "timely": sample["ready_before_motion"],
                           "actual_next": sample["next"], "actual_consumption": sample["consumption"],
                           "downward_stop": sample["downward_stop"]})
    return result


def _layout_holdout(samples: list[dict]) -> list[dict]:
    raw = np.array([(item["p_m"], item["command_depth_m"], item["joint2_velocity_rad_s"], 1.)
                    for item in samples])
    truth = np.array([item["native_travel_m"] for item in samples])
    layouts = np.array([item["seed"] for item in samples])
    folds = []
    for seed in sorted(set(layouts.tolist())):
        keep = layouts != seed
        fit, _, _, _ = np.linalg.lstsq(raw[keep], truth[keep], rcond=None)
        predicted = np.maximum(0., raw[~keep] @ fit)
        folds.append({"left_out_layout": seed, "heldout_samples": int(sum(~keep)),
                      "max_abs_error_m": float(max(abs(predicted - truth[~keep])))})
    return folds


def diagnose(root: Path) -> dict:
    archive = qualification.report(root)
    rows = archive["stages"]["calibration"]["rows"]
    native_ids = sorted(row["run_id"] for row in rows)
    if (archive["registration_id"] != "v3-batch4-button-physical-20261126"
            or len(set(native_ids)) != 4 or any(row["status"] not in {"compliant", "failed"} for row in rows)):
        raise ValueError("Proxy development requires the four original batch-four runs")
    samples = _samples(root, rows)
    folds = _layout_holdout(samples)
    e_proxy = max(abs(item["proxy_m"] - item["native_travel_m"]) for item in samples)
    e_raw = max(abs(item["p_m"] - item["native_travel_m"]) for item in samples)
    e = max(e_proxy, scoring.RESOLUTION_M, *(fold["max_abs_error_m"] for fold in folds))
    b = max(item["downward_stop"]["positive_extra_m"] for item in samples if item["downward_stop"])
    windows = [{"slot": item["slot"], "sample_sim_s": item["sample_sim_s"], "proxy_m": item["proxy_m"],
                "actual_next": item["actual_next"], "consumption_step": item["actual_consumption"]["step"]}
               for item in samples
               if item["proxy_m"] - e >= PRESS_M and item["proxy_m"] + e + b <= LIMIT_M]
    timely = sum(item["in_contact"] and item["same_time"] and item["timely"] for item in samples)
    passes = (len(samples) == timely == 16 and e < e_raw and 2 * e + b < LIMIT_M - PRESS_M
              and len({item["slot"] for item in windows}) >= 2)
    return {"status": "supports_independent_calibration" if passes else "insufficient_offline_support",
            "evidence_role": "seen_development_only", "development_native_run_ids": native_ids,
            "estimator": policy.PUBLIC_PROXY,
            "decision_samples": len(samples), "timely_synchronized_contact_samples": timely,
            "visible_contact_samples_by_view": {
                camera: sum(item["camera_tops_m"][camera] is not None for item in samples)
                for camera in policy.CAMERAS},
            "proxy_max_abs_error_m": e_proxy, "raw_hand_proxy_max_abs_error_m": e_raw,
            "layout_holdout": folds, "e_offline_m": e, "b_archived_release_m": b,
            "two_e_plus_archived_b_m": 2 * e + b, "coincident_actionable_windows": windows,
            "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.archive.resolve()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
