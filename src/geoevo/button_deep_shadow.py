"""Summarize the archived public side-edge replay alongside actual press actions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from geoevo.m3_supplement import read


def _press_segments(timing):
    segments = []
    for sample in timing:
        if sample["phase"] != "press":
            continue
        replay = sample["counterfactual_side_estimate_m"]
        native = sample["native_travel_m"]
        segments.append({
            "metrology_call": sample["metrology_call"],
            "sample_sim_s": sample["sample_sim_s"],
            "depth_m": sample["command_depth_m"],
            "edge_column_count": sample["side_edge_columns"],
            "actual_reference_binding_lost": sample["side_reference_binding_lost"],
            "actual_policy_estimator": sample["estimate_source"],
            "actual_policy_estimate_m": sample["estimate_m"],
            "actual_next_action": sample["next"],
            "actual_next_submission": sample["submission"],
            "actual_next_consumption": sample["consumption"],
            "actual_lift_clear": sample["stop_action"],
            "native_travel_m": native,
            "replayed_side_estimate_m": replay,
            "replayed_side_error_m": None if replay is None else replay - native,
        })
    return segments


def summarize(source: Path) -> dict:
    archive = read(source)
    cells = [
        {
            "slot": cell["slot"], "program": cell["program"], "native_run_id": cell["run_id"],
            "terminal": cell["status"], "peak_actual_travel_m": cell["score"]["peak_travel_m"],
            "sample_segments": _press_segments(cell["timing"]),
        }
        for cell in archive["stages"]["diagnostic"]["rows"]
    ]
    segments = [segment for cell in cells for segment in cell["sample_segments"]]
    errors = [abs(item["replayed_side_error_m"]) for item in segments if item["replayed_side_error_m"] is not None]
    return {
        "registration_id": archive["registration_id"],
        "reproduction": (
            ".venv-robosuite/bin/python -m geoevo.button_qualification "
            "--archive outputs/v3-batch6/button-deep-diagnostic report"
        ),
        "normal_readback": str(source),
        "classification": "archived_native_frames_offline_measurement_on_actual_policy_trajectory",
        "method": (
            "Reproject each archived public buttonside RGB-D blue lower edge, then subtract it "
            "from the synchronized public rest edge."
        ),
        "sample_role": "Press samples only, excluding reference, same-time repeats and prepress.",
        "causal_limit": (
            "The side replay was unavailable to the original controller. After the first actual "
            "divergence, hand rows describe the hand-selected trajectory only."
        ),
        "pixels_in_original_side_slots": (
            "The original first-press samples had valid public side edges. The policy discarded "
            "the rest-edge dictionary while rebinding the approach result."
        ),
        "press_samples": len(segments),
        "replay_available_samples": len(errors),
        "replay_max_abs_error_m": max(errors, default=None),
        "runs": cells,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic_readback", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.diagnostic_readback), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
