"""Freeze and read the four missing v6 initial-complete controls on A's seen layouts."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

from cap_harness.artifacts import atomic_json
from geoevo import decision_window_b3 as a
from geoevo import m3_task, open_budget
from geoevo.evaluation import _runtime
from geoevo.experiments import ExperimentRequest, run
from geoevo.h3_archive_evidence import (
    EVIDENCE_ERRORS,
    compare_actions,
    load_native,
    matching_fields,
)
from geoevo.h3_archive_v6 import _frozen_policy, _logical_runtime
from geoevo.m3_supplement import read, write_frozen

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = Path("outputs/gate-access-program/f")
CONFIG = REPO / "configs/geoevo/gate-access-f.json"
SEEDS = (39101, 39102, 39121, 39124)
FROZEN_MODULES = (*a.FROZEN_MODULES, Path(__file__).name)


def _plan(config: dict) -> list[ExperimentRequest]:
    if tuple(config["handled_layouts"]) != SEEDS or any(
        config[key] != value for key, value in {
            "q": "nudge", "u": "waypoints", "goal": "open_press", "condition": "button-high",
            "physics": "slider-spring-button-v6",
            "request_limits": {"max_steps": 500, "timeout_s": 150},
        }.items()
    ):
        raise ValueError("F must contain exactly the four registered button-high initial-complete controls")
    return [
        ExperimentRequest(
            slot=f"{seed}-nudge-waypoints", seed=seed, partition=config["partition"],
            condition=config["condition"], goal=config["goal"], q=config["q"], u=config["u"],
            version=config["physics"], **config["request_limits"],
            sampling={"design": "matched_seen_layout_supplement", "p_q": None, "p_u": None},
        )
        for seed in SEEDS
    ]


def requests(root: Path) -> list[ExperimentRequest]:
    plan = _plan(read(root / "registration.json"))
    if read(root / "schedule.json") != [asdict(item) for item in plan]:
        raise ValueError("The F schedule differs from its fixed four-slot registration")
    return plan


def _assert_worker_dependencies(a_root: Path, archive: Path) -> None:
    frozen = a_root / "frozen-source"
    for name in (*a.ARCHIVE_MODULES, "decision_window_b3_score.py", "experiments.py"):
        current = Path(__file__).with_name(name).read_bytes()
        if current != (frozen / name).read_bytes():
            raise ValueError(f"F's runtime dependency differs from the frozen A worker: {name}")
        if name in a.ARCHIVE_MODULES and current != (
            archive / "task-sources" / f"geoevo.{name}"
        ).read_bytes():
            raise ValueError(f"v6's original task/compiler dependency differs: {name}")
    worker_functions = {"_adapter", "_worker"}

    def worker_nodes(source: Path) -> list[str]:
        return [
            ast.dump(node) for node in ast.parse(source.read_bytes()).body
            if isinstance(node, ast.FunctionDef) and node.name in worker_functions
        ]

    if worker_nodes(Path(a.__file__)) != worker_nodes(frozen / "decision_window_b3.py"):
        raise ValueError("A's host wrapper or public worker entry changed")


def _native_locations(root: Path) -> dict[int, list[Path]]:
    locations = {seed: [] for seed in SEEDS}
    for base in ("outputs", "validation-artifacts"):
        for path in (REPO / base).rglob("run-*"):
            if path.is_relative_to(root) or not path.is_dir() or not path.parent.name.isdecimal():
                continue
            seed = int(path.parent.name)
            if seed in locations:
                locations[seed].append(path)
    return locations


def _archive_slots(root: Path, config: dict, *, strict: bool) -> dict[str, list[dict]]:
    a_root = REPO / config["same_layouts_as"]
    a_plan = a._requests(a_root)
    if tuple(dict.fromkeys(item.seed for item in a_plan)) != SEEDS:
        raise ValueError("F layouts do not reproduce the original A layout order")
    native_locations = _native_locations(root)
    reserved = read(REPO / config["formal_register"])["formal_evaluation_holdout"]
    formal_seeds = {
        seed for side in reserved["seeds_by_condition_and_button_center_y_sign"].values()
        for values in side.values() for seed in values
    }
    if len(formal_seeds) != 8 or formal_seeds.intersection(SEEDS):
        raise ValueError("F only uses A's seen layouts, outside all eight formal v6 slots")
    result = {}
    for target in _plan(config):
        trio, verified_paths = [], set()
        for item in (item for item in a_plan if item.seed == target.seed):
            if (item.condition, item.goal, item.version, item.max_steps, item.timeout_s) != (
                target.condition, target.goal, target.version, target.max_steps, target.timeout_s
            ):
                raise ValueError(f"F assignment and A controls do not match for {target.seed}")
            row = a._read_slot(a_root, item)
            try:
                native = load_native(a_root / item.slot)
                if row["status"] != "pass" or not _logical_runtime(native) or (
                    native.row["actual_q"], native.row["actual_u"]
                ) != (item.q, item.u):
                    raise ValueError(f"Unable to confirm A original program/scoring at {item.slot}")
            except EVIDENCE_ERRORS as exc:
                if strict:
                    raise
                trio.append({**row, "u": item.u, "status": "unresolved", "failure": str(exc)})
            else:
                verified_paths.add(native.run)
                trio.append({
                    **row, "u": item.u, "receipt": (a_root / row["receipt"]).relative_to(REPO).as_posix(),
                    "run": native.run.relative_to(REPO).as_posix(),
                })
        if strict and set(native_locations[target.seed]) != verified_paths:
            raise ValueError(f"Unexpected native archive cells for F's seen layout: {target.seed}")
        if strict and not a._matched_entry(REPO, trio):
            raise ValueError(f"F's original A archives do not share an entry at {target.seed}")
        result[str(target.seed)] = trio
    return result


def render_preflight(environment: dict) -> dict:
    command = """
import json
import mujoco
model = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><geom type="sphere" size="0.1"/></worldbody></mujoco>'
)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
renderer = mujoco.Renderer(model, height=32, width=32)
try:
    renderer.update_scene(data)
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    depth = renderer.render()
    print(json.dumps({"rgb_shape": rgb.shape, "depth_shape": depth.shape,
                      "data_time_s": data.time, "physical_launches": 0}))
finally:
    renderer.close()
"""
    process_env = {**os.environ, **environment}
    process_env.pop("EGL_PLATFORM", None)
    completed = subprocess.run(
        [sys.executable, "-c", command], env=process_env, capture_output=True,
        text=True, timeout=15, check=True,
    )
    observed = json.loads(completed.stdout)
    if observed != {
        "rgb_shape": [32, 32, 3], "depth_shape": [32, 32], "data_time_s": 0.0, "physical_launches": 0
    }:
        raise ValueError("OSMesa public RGB-D render preflight failed")
    return observed


def freeze(root: Path) -> list[ExperimentRequest]:
    root = root.resolve()
    config = read(CONFIG)
    slots = _plan(config)
    a_root = REPO / config["same_layouts_as"]
    archive = REPO / config["source_register"]
    common = read(REPO / config["common_start_register"])
    if read(archive / "registration.json") != common or common["initial_q"] != config["q"]:
        raise ValueError("B3 common start register differs from v6")
    runtime = _runtime()
    if not runtime == read(a_root / "runtime.json") == read(archive / "runtime.json"):
        raise ValueError("Runtime packages or VCS revisions differ from A and v6")
    _assert_worker_dependencies(a_root, archive)
    compiler, _, _ = _frozen_policy(archive / "task-sources")
    source_q, source_u = compiler["INITIAL_QS"]["nudge"], compiler["INITIAL_US"]["waypoints"]
    source = compiler["compile_pair"](source_q, source_u, q_name="nudge", u_name="waypoints").encode()
    runtime_source = m3_task.compile_pair(m3_task.INITIAL_QS["nudge"], m3_task.INITIAL_US["waypoints"],
                                         q_name="nudge", u_name="waypoints").encode()
    if source != runtime_source:
        raise ValueError("F runtime compiler differs from v6 on the complete initial program")
    common_runs = {}
    for group, seed in common["blocks"]["B3"]["development"].items():
        folder = archive / f"blocks/B3/shared/development/common-{group}-nudge-waypoints"
        native = load_native(folder)
        row = native.row
        if not (
            native.program == source and _logical_runtime(native)
            and (row["seed"], row["condition"], row["version"]) == (seed, common["groups"][group], "common")
            and (row["q"], row["u"], row["actual_q"], row["actual_u"]) == (
                "nudge", "waypoints", "nudge", "waypoints"
            )
            and (row["max_steps"], row["timeout_s"]) == (common["max_steps"], common["timeout_s"])
        ):
            raise ValueError(f"Cannot bind original initial-complete source at {folder}")
        common_runs[group] = {"receipt": native.receipt.relative_to(REPO).as_posix(),
                              "run_id": row["run_id"], "seed": seed, "task_success": row["task_success"]}
    prior = _archive_slots(root, config, strict=True)
    environment = common["backend_environment"]
    render = render_preflight(environment)
    frozen = root / "frozen-source"
    for name in FROZEN_MODULES:
        write_frozen(frozen / name, Path(__file__).with_name(name).read_bytes())
    write_frozen(frozen / "nudge.py", source)
    write_frozen(frozen / "waypoints-u.py", source_u.encode())
    a._save(root / "runtime.json", runtime)
    a._save(root / "provenance.json", {
        "common_start_native_programs": common_runs, "a_native_cells": prior,
        "missing_initial_complete_cells": list(SEEDS), "worker_and_native_scorer": a.WORKER,
        "public_entry": ["reset", "before_q"], "integrator_evidence": [a.NATIVE, a.TRACE],
        "render_preflight": render,
    })
    a._save(root / "registration.json", {
        **config, "backend_environment": environment, "worker": a.WORKER,
        "data_use": "matched comparison on previously seen A layouts only",
        "program": "frozen-source/nudge.py",
    })
    a._save(root / "schedule.json", [asdict(item) for item in slots])
    return slots


def next_slot(root: Path) -> str | None:
    """Keep independent remaining slots after a terminal result; leave a pending slot intact."""
    plan = requests(root)
    for index, item in enumerate(plan):
        case = root / item.slot
        if (case / "receipt.json").is_file():
            continue
        if case.exists() or any((root / later.slot).exists() for later in plan[index + 1:]):
            return None
        return item.slot
    return None


def execute_registered(root: Path, slot: str) -> dict:
    """Run one new F slot from the shared physical admission journal."""
    if not open_budget.registered(root.parent, root / slot):
        raise ValueError("Reserve F's physical start in the shared ledger before execution")
    if slot != next_slot(root):
        raise ValueError(f"F must run the next original slot in registration order: {slot}")
    if _runtime() != read(root / "runtime.json"):
        raise ValueError("F local runtime differs from the frozen dependencies")
    if any(Path(__file__).with_name(name).read_bytes() != (root / "frozen-source" / name).read_bytes()
           for name in FROZEN_MODULES):
        raise ValueError("A frozen F worker dependency changed")
    config = read(root / "registration.json")
    source = (root / config["program"]).read_text(encoding="utf-8")
    item = next(item for item in requests(root) if item.slot == slot)
    os.environ.pop("EGL_PLATFORM", None)
    os.environ.update(config["backend_environment"])
    return run(item, source, root, worker_module=a.WORKER)


def _match_pair(new: dict, old: dict) -> dict:
    pair = {"seed": old["seed"], "ref_q": old["q"], "ref_u": old["u"],
            "initial_run_id": new.get("run_id"), "archive_run_id": old.get("run_id"),
            "expected": 1, "observed": 0, "state": "unknown"}
    if "score" not in new or new["status"] == "unresolved":
        return {**pair, "reason": new.get("failure") or new["status"]}
    if "score" not in old or old["status"] == "unresolved":
        return {**pair, "reason": old.get("failure") or old["status"]}
    try:
        initial = load_native((REPO / new["receipt"]).parent)
        archive = load_native((REPO / old["receipt"]).parent)
        checks = matching_fields(initial, archive)
        # The F partition is a separate seen-layout supplement. All physical
        # assignment fields and resource limits still have to match.
        fields = ("condition", "goal", "seed", "version", "repeat", "max_steps", "timeout_s", "invalid_sensor")
        checks["assignment_and_limits"] = all(initial.row[key] == archive.row[key] for key in fields)
        checks["full_rgbd_calibration_and_native_reset"] = a._matched_entry(REPO, [new, old])
        checks["actual_q_u_bound"] = _logical_runtime(initial) and _logical_runtime(archive)
        checks["unique_native_runs"] = initial.row["run_id"] != archive.row["run_id"]
        if not all(checks.values()):
            return {**pair, "entry_checks": checks, "reason": "native, public or actual identity mismatch"}
        first = new["score"]["first_button_contact"]
        second = old["score"]["first_button_contact"]
        deltas = {key: new["cost"][key] - old["cost"][key] for key in ("steps_executed", "tool_calls")}
        deltas["steps_to_first_contact"] = first["step"] - second["step"] if first and second else None
        deltas["first_contact_simulator_s"] = round(first["time_s"] - second["time_s"], 9) if first and second else None
        actions = compare_actions(initial, archive)
        same_execution = actions["same_action_vectors"] and actions["same_timing_and_step_status"]
        if same_execution:
            state = "same_actions_and_step_timing"
        elif deltas["steps_executed"] == deltas["tool_calls"] == 0:
            state = "same_total_steps_and_calls_different_execution"
        else:
            state = "different_execution_and_cost"
        return {
            **pair, "entry_checks": checks, "state": state, "observed": 1,
            "delta_initial_minus_archive": deltas, "actions": actions,
            "compliant": {"initial": new["status"] == "pass", "archive": old["status"] == "pass"},
            "constraints": {"initial": new["constraints"], "archive": old["constraints"]},
        }
    except EVIDENCE_ERRORS as exc:
        return {**pair, "reason": str(exc)}


def review(root: Path) -> dict:
    root = root.resolve()
    config = read(root / "registration.json")
    prior = _archive_slots(root, config, strict=False)
    rows, comparisons = [], []
    counts = Counter()
    for item in requests(root):
        result = a._read_slot(root, item)
        if "receipt" in result:
            result["receipt"] = (root / result["receipt"]).relative_to(REPO).as_posix()
        if result.get("run"):
            result["run"] = (root / result["run"]).relative_to(REPO).as_posix()
        if "score" in result:
            try:
                if not _logical_runtime(load_native(root / item.slot)):
                    raise ValueError("Q/U differs from the native program result")
            except EVIDENCE_ERRORS as exc:
                result.update(status="unresolved", failure=str(exc))
        counts[result["status"]] += 1
        rows.append({**result, "u": item.u})
        comparisons.extend(_match_pair(result, archived) for archived in prior[str(item.seed)])
    return {
        "purpose": "Same-entry initial nudge-to-waypoints comparison on four already seen A layouts",
        "expected_f": 4, "started_f": 4 - counts["not_started"],
        "observed_valid_native_f": sum("score" in row and row["status"] != "unresolved" for row in rows),
        "states_f": dict(counts), "new_slots": rows,
        "archive_slots": prior, "new_and_archive_pairs": comparisons,
        "paired_primary": sum(row["observed"] for row in comparisons if row["ref_q"] == "nudge"),
        "expected_primary_pairs": 4,
        "physical_recoveries": 0, "experiment_actor_entries": 0, "next_slot": next_slot(root),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default=DEFAULT_ROOT, type=Path)
    parser.add_argument("--report-file", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--review", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        print(json.dumps([asdict(item) for item in freeze(args.output_root)]))
    else:
        report = review(args.output_root)
        atomic_json(args.report_file or args.output_root / "results.json", report)
        print(json.dumps({key: report[key] for key in (
            "expected_f", "started_f", "states_f", "paired_primary", "next_slot"
        )}, ensure_ascii=False))


if __name__ == "__main__":
    main()
