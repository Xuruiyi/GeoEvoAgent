"""Read a promoted retainer route and compare public aperture with same-tick native evidence."""

import argparse
import json
from pathlib import Path

from geoevo import frozen_capability, frozen_versions
from geoevo.m3_supplement import read
from geoevo.retainer_directional_policy import DIRECTIONS, MIN_OPEN_M


def _slot(loaded, archive, slot):
    result = frozen_capability.read_result(loaded, archive, request_id=slot)
    run = Path(result["native_run"])
    pair = read(run / "pair.json")
    score = result["score"]
    execution = result["workorder_execution"]
    native = pair["host_evaluation"]["final"]["directional_samples"]
    diagnostics = pair["public_policy_diagnostics"]
    reads = []
    for row in diagnostics["directional_readouts"]:
        if not row["id"].startswith("pickup_handoff"):
            continue
        step = row["sampled_step"]
        public = row["opening_m"]
        actual = native[step]["travel_m"]
        reads.append({
            "id": row["id"], "camera": row.get("opening_camera", "agentview"), "sampled_step": step,
            "available_step": row["step"], "public_mm": None if public is None else public * 1000,
            "native_mm": actual * 1000, "signed_error_mm": None if public is None else (public - actual) * 1000,
            "invalid_reason": row.get("invalid_reason"),
        })
    handoff = execution["handoff"]
    action = next(row for row in execution["decisions"] if row["phase"] == "directional_ingress")
    held, lift = score["held_open_step"], score["lift_step"]
    if (not result["verified"] or not score["success"] or score["direction_from_y"] != DIRECTIONS[pair["planned"]["goal"]]
            or action["read_status"] != "timely" or not handoff["public_ready"] or not handoff["native_ready"]):
        raise ValueError(f"Promoted scope did not retain its independently scored exit: {slot}")
    return {
        "slot": slot, "run_id": run.name, "receipt": result["receipt_path"], "reads": reads,
        "ingress_gate": {"handoff": handoff, "decision": action, "crossing_step": score["entry_step"]},
        "opening_retention": {
            "held_step": held, "initial_hold": score["opening_effect"], "lift_step": lift,
            "minimum_through_lift_mm": min(sample["minimum_travel_m"] for sample in native[held:lift + 1]) * 1000,
            "required_minimum_mm": MIN_OPEN_M * 1000, "continued": score["opening_continued"],
        },
        "final": {"place_step": score["place_step"], "clear": score["final_clear"],
                  "worker_s": result["receipt"]["wall_s"], "steps": score["steps"],
                  "score_version": score["scoring_version"], "direction_from_y": score["direction_from_y"]},
    }


def review(version_root, goal):
    """Verify the exact new scope with the frozen consumer and rescore the old scope."""
    api = "retainer-directional-v1"
    item = frozen_capability.lookup("retainer", goal, api, condition="retained", version_root=version_root)
    for condition in (None, "returning"):
        try:
            frozen_capability.lookup("retainer", goal, api, condition=condition, version_root=version_root)
        except frozen_capability.CapabilityError:
            continue
        raise ValueError(f"Unexpected condition admitted to the retained route: {condition}")
    loaded = frozen_capability.load(item, version_root=version_root)
    if loaded.route["entry"] != "closed-carrier":
        raise ValueError("The promoted route requires the normal closed carrier entry")
    request = frozen_capability.make_request(loaded, "scope-check", layout=loaded._assignment["seed"],
                                             condition="retained", entry="closed-carrier")
    for condition, entry in (("returning", "closed-carrier"), ("retained", "open-carrier")):
        try:
            frozen_capability.make_request(loaded, request.slot, layout=request.seed, condition=condition, entry=entry)
        except frozen_capability.CapabilityError:
            continue
        raise ValueError("An out-of-scope request passed the normal host binding")
    decision = read(Path(loaded.evidence[0]))
    archive = Path(decision["archive"])
    slots = [_slot(loaded, archive, row["assignment"]["slot"]) for row in decision["independent_source"]]
    parent = frozen_versions._restore_item(decision["parent"])
    old = frozen_capability.lookup(*frozen_versions._domain(parent), version_root=version_root)
    grid = frozen_versions._legacy_grid(frozen_capability.load(old, version_root=version_root),
                                        frozen_versions.DEFAULT_LEGACY)
    if old != parent or grid != {row["request_id"]: row["parent"] for row in decision["old_regression"]}:
        raise ValueError("An original retainer route or score changed")
    return {"scope": decision["scope"], "active_version": item.version, "route": loaded.route,
            "request": request.to_dict(),
            "slots": slots, "original_legacy_grid": grid, "affected_old_cells": decision["affected_old_cells"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version-root", type=Path, required=True)
    parser.add_argument("--goal", default="retainer_pick_from_right", choices=DIRECTIONS)
    args = parser.parse_args()
    print(json.dumps(review(args.version_root, args.goal), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
