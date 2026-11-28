"""Freeze, run one registered B3 request, or independently read its native evidence."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from functools import partial
import json
import os
from pathlib import Path
import subprocess

from cap_harness.artifacts import atomic_json
from geoevo import m3_task
from geoevo.decision_window_b3_score import NATIVE, TRACE, NativeReadback, score
from geoevo.evaluation import _runtime
from geoevo.experiments import ExperimentRequest, run
from geoevo.h3_archive_v6 import _actor
from geoevo.h3_retainer import SEED_RECORDS
from geoevo.m3_report import verified_rollout
from geoevo.m3_supplement import read, write_frozen

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs/geoevo/decision-window-a.json"
WORKER = "geoevo.decision_window_b3"
ARCHIVE_MODULES = ("m3_task.py", "m3_task_policy.py", "robosuite_bridge.py", "slider_program.py", "r0.py")
FROZEN_MODULES = (*ARCHIVE_MODULES, "experiments.py", Path(__file__).name, "decision_window_b3_score.py")
PROPOSAL_MENTIONS = {
    "outputs/h3-archive-comparison/b3-prospective.md",
    "项目文档/06_项目证据与下一阶段设计.md",
    "项目文档/下一批持续执行提示词.txt",
}
LIMITS = {"step_limit", "wall_timeout", "environment_truncated"}


def _save(path: Path, value) -> None:
    write_frozen(path, (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode())


def _plan(config: dict) -> list[ExperimentRequest]:
    order = config["order"]
    if len({seed for seed, _ in order}) != 4 or len(order) != 4 or any(
        sorted(routes) != ["B3-A-q", "empty", "nudge"] for _, routes in order
    ):
        raise ValueError("B3 needs four layouts with all three registered routes on each")
    return [
        ExperimentRequest(
            slot=f"{seed}-{q}", seed=seed, partition=config["partition"],
            condition=config["condition"], goal=config["goal"], q=q, u=config["u"],
            version=config["physics"], **config["request_limits"],
            sampling={"design": "balanced_fixed_panel", "p_q": None, "p_u": None},
        )
        for seed, routes in order for q in routes
    ]


def _requests(root: Path) -> list[ExperimentRequest]:
    plan = _plan(read(root / "registration.json"))
    if read(root / "schedule.json") != [asdict(request) for request in plan]:
        raise ValueError("B3 schedule differs from the frozen registration")
    return plan


def _seed_exclusion(root: Path, config: dict, seeds: list[int]) -> dict:
    scope = ["configs/geoevo", "outputs", "validation-artifacts", "项目文档"]
    globs = [*SEED_RECORDS, "*protocol*.json", "*budget*.json", "*.md", "*.txt"]
    patterns = [argument for glob in globs for argument in ("-g", glob)]
    search = subprocess.run(
        ["rg", "--hidden", "--no-ignore", "-l", "-0",
         r"\b(?:" + "|".join(map(str, seeds)) + r")\b", *patterns, "--", *scope],
        cwd=REPO, check=False, capture_output=True, text=True,
    )
    if search.returncode not in (0, 1):
        raise ValueError("Failed to scan previous seed records: " + search.stderr)
    hits = {path for path in search.stdout.split("\0")
            if path and not (REPO / path).is_relative_to(root.resolve())}
    hits.discard(CONFIG.relative_to(REPO).as_posix())
    if hits - PROPOSAL_MENTIONS:
        raise ValueError("B3 layout numbers also appear in earlier records: " + ", ".join(sorted(hits - PROPOSAL_MENTIONS)))
    native_dirs = set()
    native_dirs.update(
        int(path.parent.name) for root_path in (REPO / "outputs", REPO / "validation-artifacts")
        for path in root_path.rglob("run-*")
        if path.is_dir() and path.parent.name.isdecimal() and not path.is_relative_to(root.resolve())
    )
    if native_dirs.intersection(seeds):
        raise ValueError("A proposed layout has already been used in a native run")
    reservation = read(REPO / config["formal_register"])["formal_evaluation_holdout"]
    formal = {seed for signs in reservation["seeds_by_condition_and_button_center_y_sign"].values()
              for group in signs.values() for seed in group}
    if formal.intersection(seeds) or len(formal) != 8:
        raise ValueError("B3 must leave all eight v6 reserved layouts unopened")
    positions = {seed: m3_task.button_position(seed) for seed in seeds}
    used_positions = {m3_task.button_position(seed) for seed in native_dirs | formal}
    if (len(set(positions.values())) != len(seeds)
            or used_positions.intersection(positions.values())):
        raise ValueError("B3 button geometry overlaps an existing registered position")
    for a, b in zip(seeds[::2], seeds[1::2], strict=True):
        x1, y1, _ = positions[a]
        x2, y2, _ = positions[b]
        if (x1 - 0.020) * (x2 - 0.020) >= 0 or y1 * y2 <= 0:
            raise ValueError("The two B3 layouts per side must straddle X = 20 mm")
    return {
        "checked": seeds, "scope": scope, "record_patterns": globs,
        "proposal_mentions": sorted(hits), "prior_native_seed_count": len(native_dirs),
        "reserved_v6_seed_count": len(formal), "record_and_layout_overlaps": [],
        "button_top_world_m": positions,
    }


def freeze(root: Path) -> list[ExperimentRequest]:
    """Bind the new schedule to the exact original sources and verified donor receipt."""
    config = read(CONFIG)
    archive = REPO / config["source_register"]
    source_runtime = read(archive / "runtime.json")
    if _runtime() != source_runtime:
        raise ValueError("Runtime package or project revisions differ from frozen v6")
    for name in ARCHIVE_MODULES:
        source = Path(__file__).with_name(name)
        if source.read_bytes() != (archive / "task-sources" / f"geoevo.{name}").read_bytes():
            raise ValueError(f"v6 task or compiler source differs from frozen archive: {name}")
    q_generated, q_receipt = _actor(archive / "actors/B3-A-q", "B3", "q")
    u, u_receipt = _actor(archive / "actors/B3-A-u", "B3", "u")
    controls = {name: m3_task.INITIAL_QS[name] for name in ("nudge", "empty")}
    controls["B3-A-q"] = q_generated
    programs = {}
    for q, fragment in controls.items():
        program = m3_task.compile_pair(fragment, u, q_name=q, u_name=config["u"]).encode()
        for group in ("s0", "s1"):
            source = archive / "blocks/B3/A/development" / f"new-u-{group}-{q}-B3-A-u/program.py"
            if program != source.read_bytes() or u.encode() not in program:
                raise ValueError(f"Recompiled B3 route differs from original bytes: {q}/{group}")
        programs[q] = program
    plan = _plan(config)
    seed_path = root / "seed-exclusion.json"
    seeds = [seed for seed, _ in config["order"]]
    if not (root / "schedule.json").is_file():
        _save(seed_path, _seed_exclusion(root, config, seeds))
    elif read(seed_path)["checked"] != seeds:
        raise ValueError("The frozen seed exclusion differs from the scheduled layouts")
    frozen = root / "frozen-source"
    for name in FROZEN_MODULES:
        write_frozen(frozen / name, Path(__file__).with_name(name).read_bytes())
    for q, program in programs.items():
        write_frozen(frozen / f"{q}.py", program)
    write_frozen(frozen / "B3-A-u.py", u.encode())
    write_frozen(root / "source-baseline.json", (REPO / config["source_baseline"]).read_bytes())
    _save(root / "registration.json", {
        **config, "q_actor_provenance": q_receipt, "u_actor_provenance": u_receipt,
        "archived_matching_programs": 6, "source_u_bytes": len(u.encode()),
        "backend_environment": read(archive / "registration.json")["backend_environment"],
        "host_evidence": [TRACE, NATIVE],
    })
    _save(root / "runtime.json", source_runtime)
    _save(root / "schedule.json", [asdict(request) for request in plan])
    return plan


def _adapter(recorder, *, seed, **kwargs):
    adapter = m3_task.make_adapter(recorder, seed=seed, **kwargs)
    factory = adapter._env_factory

    def monitored(metadata):
        return NativeReadback(factory(metadata), recorder.root)

    adapter._env_factory = monitored
    return adapter


def _worker(case: Path) -> None:
    from geoevo.experiments import execute_episode

    request = ExperimentRequest(**read(case / "request.json"))
    execute_episode(
        request, case, task=m3_task.TASK, adapter_factory=partial(_adapter, seed=request.seed),
        save_public_entry=True, save_public_stages=("before_q",),
    )


def _jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _read_slot(root: Path, request: ExperimentRequest) -> dict:
    case = root / request.slot
    row = {"slot": request.slot, "seed": request.seed, "q": request.q, "status": "not_started"}
    if not case.exists():
        return row
    receipt = case / "receipt.json"
    if not receipt.is_file():
        return {**row, "status": "unresolved", "failure": "native receipt pending or missing",
                "partial_native_runs": [str(path.relative_to(root)) for path in case.glob("*/run-*")]}
    raw = read(receipt)
    row.update(receipt=str(receipt.relative_to(root)), run_id=raw.get("run_id"),
               run=raw.get("run_dir"), original_success=raw.get("task_success"),
               cost={k: raw.get(k) for k in ("wall_s", "simulator_duration_s", "steps_executed", "tool_calls")})
    if raw.get("status") != "completed":
        reason = raw.get("status", "missing_evidence")
        return {**row, "status": "limit" if reason in LIMITS else "unresolved", "failure": reason}
    try:
        if not verified_rollout(receipt, raw):
            raise ValueError("cannot bind original native terminal and receipt")
        if read(case / "request.json") != asdict(request):
            raise ValueError("request differs from frozen schedule")
        if (case / "program.py").read_bytes() != (root / "frozen-source" / f"{request.q}.py").read_bytes():
            raise ValueError("executed program differs from the frozen route")
        if (raw["q_started"] and raw["actual_q"] != request.q) or (
            raw["u_started"] and raw["actual_u"] != request.u
        ):
            raise ValueError("native Q/U identity differs from the planned route")
        path = root / raw["run_dir"]
        original = read(path / "pair.json")
        steps = _jsonl(path / "episode/steps.jsonl")
        if [step["step_index"] for step in steps] != list(range(1, raw["steps_executed"] + 1)):
            raise ValueError("ordinary native control-step index differs from declared execution length")
        row["score"] = score(
            read(path / NATIVE), _jsonl(path / TRACE), raw["steps_executed"],
            original["host_evaluation"], button_position=m3_task.button_position(request.seed),
        )
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        return {**row, "status": "unresolved", "failure": str(exc)}
    row["constraints"] = raw["constraints"]
    if row["score"]["first_overtravel"]:
        return {**row, "status": "violation", "failure": "button_travel_gt_15mm"}
    if raw["termination_reason"] in LIMITS or set(raw["constraints"]) & LIMITS or raw["steps_executed"] >= request.max_steps:
        return {**row, "status": "limit", "failure": raw["termination_reason"]}
    if not raw["task_success"]:
        return {**row, "status": "failed", "failure": raw["failed_phase"] or raw["failure_reason"]}
    if not row["score"]["new_endpoint_success"]:
        return {**row, "status": "failed", "failure": "no_valid_loaded_press_or_terminal_clearance"}
    if not (raw["q_started"] and raw["u_started"]):
        return {**row, "status": "unresolved", "failure": "missing Q/U execution identity"}
    return {**row, "status": "pass", "failure": None}


def _matched_entry(root: Path, rows: list[dict]) -> bool:
    from contextlib import ExitStack

    import numpy as np

    directories = [root / row["run"] for row in rows]
    pairs = [read(directory / "pair.json") for directory in directories]
    entries = [
        (pair["public_task_context"], pair["public_samples"]["reset"],
         pair["public_samples"]["before_q"], pair["host_evaluation"]["initial"],
         read(directory / NATIVE)["initial"], read(directory / "episode/reset.json"))
        for pair, directory in zip(pairs, directories, strict=True)
    ]
    if any(entry != entries[0] for entry in entries[1:]):
        return False
    with ExitStack() as stack:
        samples = [
            stack.enter_context(np.load(directory / pair["public_entry_frames"], allow_pickle=False))
            for directory, pair in zip(directories, pairs, strict=True)
        ]
        required = {
            "reset_rgb", "reset_depth_m",
            *(f"before_q_{camera}_{field}" for camera in (m3_task.CAMERA,)
              for field in ("rgb", "depth_m", "intrinsics", "pose")),
        }
        return all(
            required <= set(sample.files) and set(sample.files) == set(samples[0].files)
            and all(np.array_equal(sample[field], samples[0][field]) for field in sample.files)
            for sample in samples
        )


def review(root: Path) -> dict:
    """Find the only admissible successor. A stopped or unresolved prefix is terminal for A."""
    requests = _requests(root)
    rows = [_read_slot(root, request) for request in requests]
    counts = Counter(row["status"] for row in rows)
    next_slot = None
    disposition = "local_preparatory_action_gain"
    reason = None
    comparisons = []
    seen_runs = [row["run_id"] for row in rows if row.get("run_id")]
    if len(seen_runs) != len(set(seen_runs)):
        disposition, reason = "closed_unresolved", "duplicate native run identity"
    for begin in range(0, len(rows), 3):
        if reason:
            break
        trio = rows[begin:begin + 3]
        for row in trio:
            if row["status"] == "pass":
                continue
            if row["status"] == "not_started" and all(later["status"] == "not_started" for later in rows[rows.index(row):]):
                next_slot, disposition = row["slot"], "awaiting_registered_slot"
            else:
                disposition = "closed_unresolved" if row["status"] in ("unresolved", "not_started") else "closed_negative"
                reason = f"{row['slot']}: {row.get('failure', 'non-sequential native evidence')}"
            break
        if next_slot or reason:
            break
        try:
            entry_matched = _matched_entry(root, trio)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            entry_matched = False
            reason = str(exc)
        paths = {row["q"]: row for row in trio}
        best = paths["nudge"]
        step_savings = {
            q: paths[q]["cost"]["steps_executed"] - best["cost"]["steps_executed"]
            for q in ("B3-A-q", "empty")
        }
        first_contact_lead = {
            q: paths[q]["score"]["first_button_contact"]["step"]
            - best["score"]["first_button_contact"]["step"] for q in step_savings
        }
        passed = (entry_matched and step_savings["B3-A-q"] >= 5 and step_savings["empty"] >= 10
                  and all(lead > 0 for lead in first_contact_lead.values()))
        comparisons.append({
            "seed": best["seed"], "matched_public_and_native_entry": entry_matched,
            "step_savings": step_savings, "first_contact_control_steps_earlier": first_contact_lead,
            "passed": passed,
        })
        if not passed:
            disposition = "closed_negative" if entry_matched else "closed_unresolved"
            reason = reason or f"{best['seed']}: " + ("step or contact-time threshold" if entry_matched else "matched entry unavailable")
    denominator = {q: {"registered": 4, "pass": sum(row["q"] == q and row["status"] == "pass" for row in rows)}
                   for q in ("nudge", "B3-A-q", "empty")}
    return {
        "disposition": disposition, "reason": reason, "next_slot": next_slot, "denominator": len(requests),
        "started_with_case": len(requests) - counts["not_started"],
        "valid_native_terminals": sum("score" in row for row in rows),
        "states": dict(counts), "paths": denominator, "rows": rows, "layout_comparisons": comparisons,
    }


def run_slot(root: Path, slot: str) -> dict:
    """Execute exactly one admissible registered slot through the existing worker runner."""
    if _runtime() != read(root / "runtime.json"):
        raise ValueError("Installed runtime differs from the freeze")
    if any(Path(__file__).with_name(name).read_bytes() != (root / "frozen-source" / name).read_bytes()
           for name in FROZEN_MODULES):
        raise ValueError("A frozen A worker or v6 dependency changed")
    state = review(root)
    if slot != state["next_slot"]:
        raise ValueError(f"A may only submit the currently admissible slot: {state['next_slot']}")
    request = next(request for request in _requests(root) if request.slot == slot)
    source = (root / "frozen-source" / f"{request.q}.py").read_bytes()
    u = (root / "frozen-source" / "B3-A-u.py").read_bytes()
    if u != (REPO / read(root / "registration.json")["source_register"]
             / "actors/B3-A-u/candidate.py").read_bytes() or u not in source:
        raise ValueError("A donor bytes differ from the original candidate")
    os.environ.pop("EGL_PLATFORM", None)
    os.environ.update(read(root / "registration.json")["backend_environment"])
    return run(request, source.decode(), root, worker_module=WORKER)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--report-file", type=Path, help="Destination for the --review result")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--freeze", action="store_true")
    modes.add_argument("--review", action="store_true")
    modes.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.report_file and not args.review:
        parser.error("--report-file requires --review")
    if args.worker:
        _worker(args.output_root)
    elif args.freeze:
        print(json.dumps([asdict(slot) for slot in freeze(args.output_root)], ensure_ascii=False))
    else:
        report = review(args.output_root)
        atomic_json(args.report_file or args.output_root / "results.json", report)
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
