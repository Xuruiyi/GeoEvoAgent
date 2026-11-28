"""Read the seventh-batch spending chain and independently rescore native receipts."""

import argparse
from collections import Counter
import json
from pathlib import Path

from geoevo import open_budget
from geoevo.m3_supplement import read
from geoevo.v3_batch5_report import STATES, reconcile

BATCH = Path("outputs/v3-batch7")
BRANCHES = {
    "left-development": 8,
    "left-promotion": 4,
    "button-delivery": 8,
    "right-scope": 12,
    "rebound": 16,
    "short-confirmation": 8,
    "qualification": 40,
    "reference": 6,
}
LIMITS = {
    "physical_launches": 102, "control_steps": 107_400, "worker_seconds": 20_940,
    "experiment_actor_entries": 0, "input": 0, "output": 0,
    "probes": 0, "facility_recovery": 0, "real_robot_runs": 0, "new_paid_services": 0,
}
STAGES = {
    "left-development": "left-development",
    "left-promotion": "left-promotion",
    "button-delivery": "button-delivery",
    "right-scope": "right-scope",
    "rebound-face1": "rebound",
    "rebound-face2": "rebound",
    "short-confirmation": "short-confirmation",
    "qualification": "qualification",
    "d1-reference-66501": "reference",
    "d1-reference-66502": "reference",
}
STATE_BRANCHES = {
    "left-development": "retainer-development",
    "left-promotion": "promotion",
    "button-delivery": "button",
    "right-scope": "retainer-development",
    "rebound": "retainer-development",
    "short-confirmation": "retainer-short",
}


def registrations(batch):
    """Discover bound registrations and order them by their original closed parent."""
    parent = Path(read(batch / "operator-delegation.json")["parent_settlement"]).resolve()
    waiting = {}
    for name, branch in STAGES.items():
        archive = batch / name
        if not (archive / open_budget.CONFIG).is_file():
            continue
        config = read(archive / "registration.json")
        origin = Path(config["parent_settlement"]).resolve()
        if origin in waiting:
            raise ValueError(f"More than one registration spends the same parent: {origin}")
        waiting[origin] = (branch, archive)
    ordered = []
    while parent in waiting:
        entry = waiting.pop(parent)
        ordered.append(entry)
        parent = (entry[1] / "budget.json").resolve()
    if waiting:
        raise ValueError(f"Registrations left outside the spending chain: {list(waiting)}")
    return ordered


def report(batch=BATCH):
    result = reconcile(registrations(batch), batch=batch, branches=BRANCHES, base_limits=LIMITS,
                       state_branches=STATE_BRANCHES)
    state_counts = Counter(dict.fromkeys(STATES, 0))
    allocation = Counter()
    released = Counter(dict.fromkeys(LIMITS, 0))
    launched_layouts = set()
    registered_layouts = {}
    for row in result["registrations"]:
        archive = Path(row["archive"])
        state_counts.update(row["states"])
        allocation[row["branch"]] += row["denominator"]
        released.update(row["released"])
        runs = open_budget.inspect(archive)
        observed = {read(archive / case / "request.json")["seed"]
                    for case, receipt in runs["cases"].items() if receipt["run"] is not None}
        if launched_layouts & observed:
            raise ValueError(f"Native layouts must be independent between branches: {archive}")
        registered_layouts[archive.name] = sorted(observed)
        launched_layouts.update(observed)
    result.update(states=dict(state_counts), original_denominator=sum(state_counts.values()),
                  released_allocation=dict(released),
                  branches={branch: {"limit": cap, "registered": allocation[branch],
                                     "never_reserved": cap - allocation[branch]} for branch, cap in BRANCHES.items()},
                  batch7_seen_seeds=sorted(launched_layouts), launched_layouts_by_archive=registered_layouts)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=BATCH)
    args = parser.parse_args()
    print(json.dumps(report(args.batch), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
