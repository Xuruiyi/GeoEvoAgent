"""Read the eighth-batch spending chain and independently rescore native receipts."""

import argparse
from collections import Counter
import json
from pathlib import Path

from geoevo import open_budget
from geoevo.m3_supplement import read
from geoevo.v3_batch5_report import STATES, reconcile

BATCH = Path("outputs/v3-batch8")
STAGES = {
    "rebound-face1": "rebound", "rebound-face2": "rebound", "rebound-face3": "rebound",
    "short-confirmation": "short-confirmation", "qualification": "qualification", "p1": "p1",
    "d1-reference-66501": "reference", "d1-reference-66502": "reference",
    "returning-promotion-left": "promotion", "returning-promotion-right": "promotion",
    "alternative": "alternative", "retainer-regression": "retainer-regression",
}
STATE_BRANCHES = {"rebound": "retainer-development", "short-confirmation": "retainer-short",
                  "retainer-regression": "promotion"}


def registrations(batch, initial_parent):
    """Order registrations by the closed parent they actually spend."""
    waiting = {}
    for name, branch in STAGES.items():
        root = batch / name
        if not (root / open_budget.CONFIG).is_file():
            continue
        config = read(root / "registration.json")
        parent = config.get("parent_settlement")
        if branch == "p1" and parent is None:
            parent = Path(config["admission_host"]["qualification_archive"]) / "budget.json"
        parent = Path(parent).resolve()
        if parent in waiting:
            raise ValueError(f"More than one registration spends the same parent: {parent}")
        waiting[parent] = (branch, root)
    ordered = []
    parent = Path(initial_parent).resolve()
    while parent in waiting:
        pair = waiting.pop(parent)
        ordered.append(pair)
        parent = (pair[1] / "budget.json").resolve()
    if waiting:
        raise ValueError(f"Registrations outside the spending chain: {list(waiting)}")
    return ordered


def report(batch=BATCH):
    delegation = read(batch / "operator-delegation.json")
    branches = delegation["branch_limits"]
    limits = delegation["batch_limits"]
    layout = read(batch / "layout-exclusions.json")
    parent = read(batch / "parent-readback.json")
    archived = registrations(batch, delegation["parent_settlement"])
    result = reconcile(archived, batch=batch, branches=branches, base_limits=limits, state_branches=STATE_BRANCHES)
    states = Counter(dict.fromkeys(STATES, 0))
    allocated, released = Counter(), Counter(dict.fromkeys(limits, 0))
    seen = set()
    by_archive = {}
    for row in result["registrations"]:
        archive = Path(row["archive"])
        states.update(row["states"])
        allocated[row["branch"]] += row["denominator"]
        released.update(row["released"])
        physical = open_budget.inspect(archive)
        launched = {read(archive / case / "request.json")["seed"]
                    for case, receipt in physical["cases"].items() if receipt["run"] is not None}
        planned = set(layout["panels"].get(archive.name, layout["panels"].get(row["branch"], ())))
        if seen & launched or launched - planned:
            raise ValueError(f"Native layout outside its own independent panel: {archive}")
        by_archive[archive.name] = sorted(launched)
        seen |= launched
    result.update(states=dict(states), original_denominator=sum(states.values()), released_allocation=dict(released),
                  parent_original_denominator=parent["original_denominator"],
                  branches={branch: {"limit": cap, "registered": allocated[branch],
                                     "never_reserved": cap - allocated[branch]} for branch, cap in branches.items()},
                  batch8_seen_seeds=sorted(seen), launched_layouts_by_archive=by_archive)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=BATCH)
    args = parser.parse_args()
    print(json.dumps(report(args.batch), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
