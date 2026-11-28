"""Read three frozen capabilities and their saved host results."""

import argparse
import json
from pathlib import Path

from geoevo.frozen_capability import load, lookup, read_result

REPO = Path(__file__).resolve().parents[1]
SLIDER_DELIVERY = REPO / "outputs/frozen-capability-delivery/physical"
RETAINER_DELIVERY = REPO / "outputs/retainer-capability-delivery"


def consume(retainer_batch: Path, retainer_request: str | None) -> list[dict]:
    cases = (
        ("slider", "open_clear", "slider-rgbd-v1", "parent-1", SLIDER_DELIVERY / "m2_known", None),
        ("slider-button", "open_press", "slider-spring-button-v6", "routed-B1-A-q-B1-A-u",
         SLIDER_DELIVERY / "v6_known", None),
        ("retainer", "unload_carrier_pick_place", "sliding-retainer-pick-place-v1",
         "retainer-public-v4-empty-feedback", retainer_batch, retainer_request),
    )
    results = []
    for task, goal, api, version, root, request_id in cases:
        capability = lookup(task, goal, api, version=version)
        loaded = load(capability)
        result = read_result(loaded, root, request_id=request_id)
        receipt = result["receipt"] or {}
        results.append({
            "task": task, "goal": goal, "api": api, "version": capability.version,
            "successor": capability.successor, "scoring": capability.scoring,
            "program": str(loaded.source_path), "decision": loaded.evidence[0],
            "route": loaded.route, "state": result["state"],
            "request_id": request_id, "request": result["request"],
            "host_registration": result.get("host_registration"),
            "receipt": result.get("receipt_path"), "run_id": receipt.get("run_id"),
            "host_terminal": result.get("host_evaluation_file"),
            "native_outcome": result.get("native_outcome"),
            "success": receipt.get("task_success"),
            "host_endpoint_success": (result.get("host_score") or {}).get("endpoint_success"),
            "steps": receipt.get("steps_executed"), "calls": receipt.get("tool_calls"),
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retainer-batch", type=Path, default=RETAINER_DELIVERY)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--retainer-request", default="known-retained")
    source.add_argument("--historical-retainer", action="store_true")
    args = parser.parse_args()
    if args.historical_retainer:
        root, request_id = REPO / "outputs/h3-retainer/confirmation", None
    else:
        root, request_id = args.retainer_batch, args.retainer_request
    print(json.dumps(consume(root, request_id), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
