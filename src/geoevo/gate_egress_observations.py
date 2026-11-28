"""Recompute release transitions from the closed first pair's native samples."""

import argparse
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo.decision_window_gate_task import RADIUS, SUPPORT_EDGE_X
from geoevo.m3_supplement import read

ROOT = Path("outputs/gate-egress-program")


def report(root):
    quality = read(root / "entry-first/task-quality.json")
    index = {row["run_id"]: row for row in read(root / "receipt-index.json")}
    result = []
    for row in quality["slots"]:
        if not row["verified"]:
            continue
        record = index[row["run_id"]]
        final = read(root / record["run"] / "pair.json")["host_evaluation"]["final"]
        events = final["native_events"]
        cleared = events.get("stopper_cleared")
        offset = final["fixture_offset_m"][0]
        samples = [dict(zip(final["sample_columns"], values, strict=True)) for values in final["native_samples"]]

        def summarize(sample):
            return {key: sample[key] for key in ("step", "native_s", "ramp_contact", "chute_contact", "stopper_m")} | {
                "workpiece_local_x_m": sample["workpiece_x_m"] - offset,
            }

        losses = [
            {"last_ramp_sample": summarize(before), "first_sample_without_ramp": summarize(after)}
            for before, after in zip(samples, samples[1:])
            if before["ramp_contact"] and not after["ramp_contact"]
        ]
        result.append({
            "slot": row["slot"], "native_run_id": row["run_id"], "receipt": record["receipt"],
            "stopper_cleared": cleared, "support_departure": events.get("support_departure"),
            "sampled_ramp_losses": losses, "guided": events.get("guided"),
            "fork": events.get("passed_fork"), "stable_receiver": events.get("stable_receiver"),
            "violations": final["physical_violations"],
        })
    return {
        "required_departure_local_x_m_at_contact_loss": SUPPORT_EDGE_X - RADIUS,
        "control_sample_hz": 20,
        "rows": result,
        "scope": "The original event is evaluated at each native substep. The stored ramp sample bracket "
                 "has control-step resolution and cannot locate the exact loss substep or establish "
                 "simultaneous edge crossing and support contact loss.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--report-file", type=Path)
    args = parser.parse_args()
    result = report(args.root)
    if args.report_file:
        atomic_json(args.report_file, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
