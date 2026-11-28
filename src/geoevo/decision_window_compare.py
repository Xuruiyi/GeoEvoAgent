"""Validate gate-worker binding without launching physical or model workers."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from cap_harness.artifacts import atomic_json
from geoevo import open_actor, open_compare
from geoevo.m3_supplement import planned_requests, read


def _fixture_config(task) -> dict:
    config = read(open_compare.DEFAULT_CONFIG)
    # Synthetic assignments have no standing in the physical partition plan.
    for block in config["blocks"].values():
        for partition in block.values():
            for group, values in partition.items():
                partition[group] = (
                    1_000_000 + values if isinstance(values, int)
                    else [1_000_000 + seed for seed in values]
                )
    config.update(
        id="decision-window-compare-offline-fixture",
        task=task.WORKER_MODULE,
        task_sources=[task.WORKER_MODULE, "geoevo.decision_window_gate_policy"],
        groups=dict(zip(("s0", "s1"), task.CONDITIONS, strict=True)),
        initial_q="probe_forward",
        strong_u="strong" if "strong" in task.INITIAL_US else "forward_first",
        backup_u="back_first",
        max_steps=task.MAX_STEPS,
        timeout_s=task.TIMEOUT_S,
        workers=8,
        block_workers=1,
    )
    return config


def _check_comparator(task) -> dict:
    config = _fixture_config(task)
    actor = read(open_actor.DEFAULT_CONFIG)
    with TemporaryDirectory(prefix="decision-window-comparator-fixture-") as directory:
        base = Path(directory)
        comparator = base / "comparison.json"
        qualified = base / "synthetic-task-evidence.json"
        offline_actor = base / "offline-actor.json"
        atomic_json(comparator, config)
        atomic_json(qualified, {
            "test_only": True, "passed_task_gate": True,
            "task_version": task.VERSION, "response_resolution_m": task.PROBE_FLOOR_M,
        })
        atomic_json(offline_actor, {**actor, "backend": open_actor.OFFLINE})
        try:
            open_compare.init(base / "live", comparator, qualified)
        except ValueError as exc:
            if "Supply qualified task evidence" not in str(exc):
                raise
        else:
            raise ValueError("The live comparator accepted a synthetic qualification")
        root = base / "offline"
        config = open_compare.init(root, comparator, qualified, offline_actor)
        frozen, bound = open_compare._load(root)
        if frozen != config or bound is not task:
            raise ValueError("Offline reload changed the comparator's worker binding")
        qs, us = open_compare._initial_pools(config, bound)
        pairs = [((q, q), (u, u)) for q, u in product(qs, us)]
        counts = {}
        for name, block in config["blocks"].items():
            items = open_compare._items(config, bound, block, "common", pairs, qs, us)
            counts[name] = dict(Counter(request.condition for request, _ in items))
            if counts[name] != dict.fromkeys(task.CONDITIONS, 4):
                raise ValueError("Common fixture did not match both native physical conditions")
            for request, source in items:
                open_compare._check_source(source)
                if request.q == "empty" and request.u == config["strong_u"]:
                    if source.encode() != (root / "starting-program.py").read_bytes():
                        raise ValueError("Common strong path is not the frozen comparator start")
        stage_ids = {kind: f"fixture-{kind}" for kind in open_compare.STRUCTURED}
        for arm in ("A", "B"):
            open_compare._proposal_prompt(config, bound, arm, "Q1", stage_ids, [], qs, us, {})
    return {
        "test_only": True, "live_rejected_synthetic_qualification": True,
        "worker": task.WORKER_MODULE, "task_version": task.VERSION,
        "common_fixture_assignments": counts,
        "initial_sources_compile": True, "strong_path_frozen_and_reloaded": True,
        "fixture_common_u_label": config["strong_u"],
        "native_strong_label_in_control_pool": "strong" in task.INITIAL_US,
        "experiment_entries": 0, "physical_launches": 0,
    }


def _read_panel(task, panel: Path, formal: set[int]) -> dict:
    registered = read(panel / "registration.json")
    schedule = read(panel / "schedule.json")
    slots, seeds, seen = [], set(), set()
    if registered["worker_module"] != task.WORKER_MODULE:
        raise ValueError(f"Gate panel has a different worker: {panel}")
    expected = planned_requests(registered, registered["active_stage"], goal=task.GOAL, version=task.VERSION)
    if schedule != [asdict(request) for request in expected]:
        raise ValueError(f"Gate schedule differs from the frozen worker assignment: {panel}")
    for item in schedule:
        if (
            item["seed"] in formal or item["condition"] not in task.CONDITIONS
            or item["goal"] != task.GOAL
            or (item["max_steps"], item["timeout_s"]) != (task.MAX_STEPS, task.TIMEOUT_S)
        ):
            raise ValueError(f"Unexpected or reserved gate assignment: {item}")
        seeds.add(item["seed"])
        artifact = panel / item["slot"] / "receipt.json"
        row = {"slot": item["slot"], "condition": item["condition"]}
        if not artifact.is_file():
            slots.append({**row, "state": "no_outer_receipt"})
            continue
        receipt = read(artifact)
        row.update(receipt=str(artifact), worker_status=receipt.get("status"))
        if (
            receipt.get("worker_module") != task.WORKER_MODULE
            or read(artifact.with_name("request.json")) != item
        ):
            raise ValueError(f"Gate receipt differs from the frozen worker or assignment: {artifact}")
        if not open_compare._verify(artifact, receipt):
            slots.append({**row, "state": "unverified_terminal"})
            continue
        run_id = receipt["run_id"]
        if run_id in seen:
            raise ValueError(f"Repeated gate run identity: {run_id}")
        seen.add(run_id)
        run = panel / receipt["run_dir"]
        case_source = artifact.with_name("program.py").read_bytes()
        if case_source != (panel / "frozen-source" / f"{item['u']}.py").read_bytes():
            raise ValueError(f"Gate attempt changed the frozen source: {artifact}")
        pair = read(run / "pair.json")
        host = pair["host_evaluation"]
        for phase in ("initial", "final"):
            if (
                host[phase]["condition"] != item["condition"]
                or host[phase]["linkage_rad_per_m"] != task.LINKAGE[item["condition"]]
            ):
                raise ValueError(f"Gate receipt has a different native condition: {artifact}")
        native_actions = open_compare._native_action_trace(
            run / "episode" / "steps.jsonl", receipt["steps_executed"],
        )
        slots.append({
            **row, "state": "verified_native", "run_id": run_id,
            "native_action_count": len(native_actions), "complete_success": receipt["task_success"],
            "constraints": receipt["constraints"],
        })
    return {
        "panel": str(panel), "stage": registered["active_stage"],
        "seeds": sorted(seeds), "denominator": len(schedule), "slots": slots,
    }


def _check_gate_plan(task, config: dict, formal: set[int]) -> dict:
    from geoevo import decision_window_gate_policy as policy

    if config["worker_module"] != task.WORKER_MODULE:
        raise ValueError("Gate plan has a different native worker")
    stages = {**config["stages"], "independent": config["conditional_independent"]}
    expected = {"development-screen": 8, "development-cross": 12,
                "development-cross-repetition": 4, "independent": 8}
    seen = set(formal)
    assignments = {}
    for stage, cells_expected in expected.items():
        spec = stages[stage]
        seeds = {seed for seed, _ in spec["cells"]}
        required = set(product(seeds, task.CONDITIONS))
        slots = len(spec["cells"]) * sum(path.get("repeats", 1) for path in spec["paths"])
        if (
            slots != cells_expected or seeds.intersection(seen)
            or len(required) != len(spec["cells"])
            or {tuple(cell) for cell in spec["cells"]} != required
        ):
            raise ValueError(f"Gate plan uses an incorrect denominator or repeated layout: {stage}")
        seen.update(seeds)
        assignments[stage] = {"denominator": slots, "seeds": sorted(seeds)}
    strong = next(path for path in stages["independent"]["paths"] if path["id"] == "strong")
    if policy.source_for(*strong["args"]) != open_compare._parent(_fixture_config(task), task)[1]:
        raise ValueError("Planned gate strong start differs from the comparator start")
    return {"partitions": assignments, "planned_strong_source_matches_comparator": True}


def report(root: Path, panels: list[Path], gate_config: Path, *, offline: bool) -> dict:
    from geoevo import decision_window_gate_task as task

    registration = read(root / "pilot-registration.json")
    formal = set(registration["formal_excluded_seeds"])
    native = [_read_panel(task, panel, formal) for panel in panels]
    phase_seeds = set()
    for panel in native:
        if panel["stage"] in {
            "development-screen", "development-cross", "development-cross-repetition",
            "development-independent", "confirmation-independent",
        }:
            if phase_seeds.intersection(panel["seeds"]):
                raise ValueError("The original gate panels use overlapping layouts")
            phase_seeds.update(panel["seeds"])
    return {
        **({"offline_comparator": _check_comparator(task)} if offline else {}),
        "gate_plan": _check_gate_plan(task, read(gate_config), formal),
        "formal_excluded_seeds": sorted(formal),
        "native_gate_panels": native,
        "registered_gate_layouts_disjoint_from_formal": True,
        "physical_admission": "requires independently qualified B",
        "real_submissions": 0, "physical_launches": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/decision-window-program"))
    parser.add_argument("--gate-config", type=Path, default=Path("configs/geoevo/decision-window-b.json"))
    parser.add_argument("--panel", action="append", type=Path, default=[])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.root, args.panel, args.gate_config, offline=args.offline)
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
