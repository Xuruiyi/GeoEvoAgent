"""Preregister and run the second-batch independent confirmation and routed replay."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from cap_harness.artifacts import atomic_json
from geoevo.experiments import ExperimentRequest, collect_pairs
from geoevo.r1 import ShallowTree, diagnose, panel_summary, read_response, succeeded

CONFIG = Path(__file__).resolve().parents[2] / "configs/geoevo/batch2-protocol.json"
WORKER_MODULE = "geoevo.constraint_scene"


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _source(tree: ShallowTree) -> str:
    from geoevo.constraint_scene import program_source

    route = None if tree.threshold is None else (tree.threshold, tree.low, tree.high)
    return program_source(tree.q, tree.low, route=route)


def _install_backend(config: dict) -> None:
    os.environ.pop("EGL_PLATFORM", None)
    os.environ.update(config["backend_environment"])


def _fixed_panel(config: dict, panel: dict) -> list[ExperimentRequest]:
    slots = []
    for seed, condition, q, u in product(
        panel["seeds"], config["conditions"], config["trials"], config["controls"]
    ):
        slots.append(_request(config, panel, seed, condition, f"{q}-{u}", q, u))
    return slots


def _request(config, panel, seed, condition, label, q, u) -> ExperimentRequest:
    return ExperimentRequest(
        f"{seed:02d}-{condition}-{label}",
        seed=seed,
        partition=panel["partition"],
        condition=condition,
        goal=config["goal"],
        q=q,
        u=u,
        version=config["id"],
        max_steps=config["confirmation"]["max_steps"],
        timeout_s=config["confirmation"]["timeout_s"],
        sampling={"strategy": "registered_full_cross", "p_q": None, "p_u": None},
    )


def _geometry(config: dict, panel: dict) -> dict:
    from geoevo.constraint_scene import geometry_offset

    source = {seed: tuple(geometry_offset(seed)) for seed in config["development_seeds"]}
    held_out = {seed: tuple(geometry_offset(seed)) for seed in panel["seeds"]}
    if (
        set(source) & set(held_out)
        or set(source.values()) & set(held_out.values())
        or len(set(held_out.values())) != len(held_out)
        or list(held_out.values()) != list(map(tuple, panel["geometry_offsets_m"]))
    ):
        raise ValueError("Registered and actual disjoint geometry instances disagree")
    return {"development": source, "held_out": held_out}


def _read_development(summaries: list[Path], config: dict) -> list[tuple[dict, dict]]:
    scene = _read(Path(config["scene_configuration"]))
    stage = scene["development"][str(config["fit_development_wave"])]
    evidence = []
    for summary in summaries:
        data = _read(summary)
        rows = data.get("cases", data.get("receipts"))
        if rows is None:
            raise ValueError(f"Missing request list in {summary}")
        for row in rows:
            if row["partition"] != config["source_partition"]:
                raise ValueError(f"Non-development input in {summary}")
            if row["version"] != stage["version"]:
                raise ValueError(f"Use only development version {stage['version']}")
            program = summary.parent / row["slot"] / "program.py"
            if program.read_text(encoding="utf-8") != _source(ShallowTree(row["q"], row["u"])):
                raise ValueError(
                    f"Development program differs from locked policy for {row['slot']}"
                )
            evidence.append((row, _pair(summary.parent, row)))
    groups = Counter(_cell(row) for row, _ in evidence)
    expected = set(map(tuple, stage["slots"]))
    if set(groups) != expected or any(count != 1 for count in groups.values()):
        raise ValueError(
            "Source summaries must contain exactly the registered development crossing"
        )
    if any(row["goal"] != config["goal"] for row, _ in evidence):
        raise ValueError("Source and confirmation goals differ")
    return evidence


def _cell(row: dict) -> tuple:
    return tuple(row[field] for field in ("seed", "condition", "q", "u"))


def _pair(directory: Path, row: dict) -> dict:
    if row.get("run_dir"):
        path = directory / row["run_dir"] / "pair.json"
        if path.is_file():
            return _read(path)
    return {}


def _terminal(row: dict, pair: dict) -> bool:
    samples = pair.get("public_samples", {})
    endpoint = pair.get("host_evaluation", {}).get("final", {})
    return (
        row.get("status") == "completed"
        and row.get("program_ok") is True
        and row.get("environment_closed") is True
        and not row.get("constraints")
        and not row.get("finalization_errors")
        and row.get("u_started") is True
        and samples.get("after_stroke") is not None
        and samples.get("after_u") is not None
        and endpoint.get("successor_complete") is True
    )


def _probe_evidence(rows: list[tuple[dict, dict]], config: dict) -> dict:
    from geoevo.constraint_scene import geometry_offset

    q = config["decision_trial"]
    positions = defaultdict(list)
    responses = defaultdict(list)
    resolution = []
    counts = Counter()
    for row, pair in rows:
        if row["q"] != q:
            continue
        condition = row["condition"]
        counts[condition] += 1
        if (response := read_response(row)) is not None:
            positions[geometry_offset(row["seed"]), condition].append(response)
            responses[condition].append(response)
        value = pair.get("readout_resolution_m")
        if isinstance(value, (int, float)) and math.isfinite(value) and value > 0:
            resolution.append(float(value))
    return {
        "expected_responses": dict(counts),
        "valid_responses": {key: len(values) for key, values in responses.items()},
        "intervals_m": {key: [min(values), max(values)] for key, values in responses.items()},
        "within_instance_condition_span_m": {
            f"{offset}/{condition}": max(values) - min(values)
            for (offset, condition), values in positions.items()
        },
        "metric_pixel_count": len(resolution),
        "worst_metric_pixel_m": max(resolution, default=None),
    }


def _freeze_threshold(rows: list[tuple[dict, dict]], config: dict) -> dict:
    response = _probe_evidence(rows, config)
    by_condition = response["intervals_m"]
    result = {"Q": config["decision_trial"], "source_response": response, "tree": None}
    expected = response["expected_responses"]
    if (
        response["valid_responses"] != expected
        or response["metric_pixel_count"] != sum(expected.values())
        or sorted(by_condition) != sorted(config["conditions"])
    ):
        result["status"] = "source_readout_unverified"
        return result
    margin = max(
        response["worst_metric_pixel_m"],
        2 * max(response["within_instance_condition_span_m"].values()),
    )
    low, high = sorted(by_condition, key=by_condition.__getitem__)
    gap = by_condition[high][0] - by_condition[low][1]
    threshold = by_condition[low][1] + gap / 2
    result.update(source_gap_m=gap, margin_m=margin, low_condition=low, high_condition=high)
    if gap < 2 * margin:
        result["status"] = "source_response_intervals_too_close"
        return result

    def wins(condition):
        winning = []
        for u in config["controls"]:
            if u == config["common_feedback"]:
                continue
            cell = [
                (row, pair)
                for row, pair in rows
                if (row["condition"], row["q"], row["u"]) == (condition, result["Q"], u)
            ]
            if cell and all(succeeded(row) and _terminal(row, pair) for row, pair in cell):
                winning.append(u)
        return winning

    left, right = wins(low), wins(high)
    result["source_successful_specialists"] = {low: left, high: right}
    if len(left) != 1 or len(right) != 1 or left == right:
        result["status"] = "source_reciprocal_specialists_unverified"
        return result
    result.update(
        status="locked", tree=asdict(ShallowTree(result["Q"], left[0], right[0], threshold))
    )
    return result


def prepare(config_path: Path, summaries: list[Path], directory: Path) -> dict:
    """Save the full independent panel and development-only threshold before any reset."""
    config = _read(config_path)
    panel = config["confirmation"]
    geometry = _geometry(config, panel)
    rows = _read_development(summaries, config)
    frozen = _freeze_threshold(rows, config)
    slots = _fixed_panel(config, panel)
    if len(slots) != panel["denominator"]:
        raise ValueError("Fixed crossing does not match the registered denominator")
    directory.mkdir(parents=True)
    sources = directory / "frozen_sources"
    sources.mkdir()
    for q, u in product(config["trials"], config["controls"]):
        (sources / f"{q}-{u}.py").write_text(_source(ShallowTree(q, u)), encoding="utf-8")
    if frozen["tree"] is not None:
        (sources / "routed.py").write_text(_source(ShallowTree(**frozen["tree"])), encoding="utf-8")
    from geoevo import constraint_scene

    (sources / "scene.py").write_text(Path(constraint_scene.__file__).read_text(), encoding="utf-8")
    registration = {
        "config": config,
        "scene": _read(Path(config["scene_configuration"])),
        "instances": geometry,
        "development_summaries": [str(path.resolve()) for path in summaries],
        "development_run_ids": [row.get("run_id") for row, _ in rows],
        "threshold_frozen_before_confirmation": frozen,
        "model_calls": 0,
    }
    atomic_json(directory / "schedule.json", [asdict(slot) for slot in slots])
    atomic_json(directory / "registration.json", registration)
    return registration


def _execute(
    directory: Path, items: list[tuple[ExperimentRequest, str]], workers: int
) -> list[dict]:
    # A receipt counts once. A started slot with no receipt remains missing in the original panel.
    pending = [(slot, source) for slot, source in items if not (directory / slot.slot).exists()]
    host_error = None
    if pending:
        try:
            collect_pairs(pending, directory, workers=workers, worker_module=WORKER_MODULE)
        except (OSError, ValueError) as exc:
            host_error = f"{type(exc).__name__}: {exc}"
    rows = []
    for slot, _ in items:
        path = directory / slot.slot / "receipt.json"
        if path.is_file():
            rows.append(_read(path))
        else:
            rows.append(
                {
                    **asdict(slot),
                    "status": "missing_evidence",
                    "task_success": False,
                    "failure_reason": host_error or "interrupted_without_receipt",
                    "constraints": [],
                    "run_id": None,
                }
            )
    return rows


def _verify_scene_lock(directory: Path, config: dict) -> None:
    from geoevo import constraint_scene

    source = directory / "frozen_sources/scene.py"
    if Path(constraint_scene.__file__).read_bytes() != source.read_bytes():
        raise ValueError("Active simulator scene differs from registered scene source")
    if (
        _read(Path(config["scene_configuration"]))
        != _read(directory / "registration.json")["scene"]
    ):
        raise ValueError("Active simulator scene configuration differs from registration")


def _phase_records(run: Path, pair: dict) -> dict:
    phase_file = pair.get("public_entry_frames")
    before = pair.get("public_samples", {}).get("before_q")
    if not phase_file or not before:
        return {}
    result = _read(run / "source/program-result.json").get("result", {})
    before_observation = result.get("before_q")
    if not before_observation:
        return {}
    with (run / "episode/steps.jsonl").open(encoding="utf-8") as steps:
        prefix = []
        for line in steps:
            step = json.loads(line)
            if step["simulator_time_s"] > before["timestamp_s"] + 1e-9:
                break
            prefix.append(step)
    with np.load(run / phase_file, allow_pickle=False) as payload:
        return {
            "task_context": pair["public_task_context"],
            "reset_metadata": _read(run / "episode/reset.json")["observation"],
            "before_q_metadata": before_observation,
            "reset_rgb": payload["reset_rgb"],
            "reset_depth_m": payload["reset_depth_m"],
            "before_q_rgb": payload["before_q_rgb"],
            "before_q_depth_m": payload["before_q_depth_m"],
            "prefix_steps": prefix,
        }


def _public_ambiguity(directory: Path, rows: list[tuple[dict, dict]]) -> dict:
    reference = {}
    matched = defaultdict(Counter)
    missing = []
    unequal = []
    for row, pair in rows:
        slot, seed = row["slot"], row["seed"]
        try:
            record = _phase_records(directory / row["run_dir"], pair) if pair else {}
        except (OSError, KeyError, ValueError):
            record = {}
        if not record:
            missing.append(slot)
            continue
        base = reference.setdefault(seed, record)
        changes = [
            key
            for key, value in record.items()
            if not (
                np.array_equal(value, base[key], equal_nan=True)
                if isinstance(value, np.ndarray)
                else value == base[key]
            )
        ]
        if changes:
            unequal.append({"slot": slot, "fields": changes})
        else:
            matched[str(seed)][row["condition"]] += 1
    return {
        "verified": not missing and not unequal and bool(reference),
        "matched_requests_by_instance_and_condition": dict(matched),
        "missing": missing,
        "unequal": unequal,
    }


def _by_cell(rows: list[dict], fields: tuple[str, ...]) -> list[dict]:
    cells = defaultdict(list)
    for row in rows:
        cells[tuple(row[field] for field in fields)].append(row)
    return [
        dict(zip(fields, key, strict=True), **panel_summary(cell)) for key, cell in cells.items()
    ]


def _observed_geometry(rows: list[tuple[dict, dict]], config: dict) -> dict:
    from geoevo.constraint_scene import geometry_offset

    checked = defaultdict(list)
    mismatched = []
    for row, pair in rows:
        expected = np.asarray(config["slider_origin_world_xy_m"]) + geometry_offset(row["seed"])
        initial = pair.get("host_evaluation", {}).get("initial", {})
        position = initial.get("slider_start_world_xy_m")
        if position is None or not np.allclose(position, expected, rtol=0, atol=1e-12):
            mismatched.append(row["slot"])
        else:
            checked[row["seed"]].append(row["slot"])
    return {
        "verified": not mismatched and bool(checked),
        "matched_slots": dict(checked),
        "mismatched_slots": mismatched,
    }


def _physical_evidence(row: dict, pair: dict, control_hz: int) -> dict:
    samples = pair.get("public_samples", {})
    phase_times = {key: sample["timestamp_s"] for key, sample in samples.items()}
    elapsed = pair.get("q_response", {}).get("elapsed_simulator_s")
    return {
        "slot": row["slot"],
        "run_id": row.get("run_id"),
        "phase_times_s": phase_times,
        "probe_actions": round(elapsed * control_hz) if elapsed is not None else None,
        "host_endpoint": pair.get("host_evaluation", {}).get("final"),
        "public_policy_diagnostics": pair.get("public_policy_diagnostics"),
    }


def confirm(directory: Path) -> dict:
    """Execute the registered fixed crossing and compute the predeclared gate."""
    if (directory / "summary.json").is_file():
        raise ValueError("Confirmation already closed; read its registered summary")
    registration = _read(directory / "registration.json")
    config = registration["config"]
    _install_backend(config)
    _verify_scene_lock(directory, config)
    slots = [ExperimentRequest(**item) for item in _read(directory / "schedule.json")]
    if slots != _fixed_panel(config, config["confirmation"]):
        raise ValueError("Confirmation schedule differs from registered complete crossing")
    items = [
        (slot, (directory / f"frozen_sources/{slot.q}-{slot.u}.py").read_text()) for slot in slots
    ]
    started = time.monotonic()
    rows = _execute(directory, items, config["confirmation"]["workers"])
    pairs = [(row, _pair(directory, row)) for row in rows]
    ambiguity = _public_ambiguity(directory, pairs)
    geometry = _observed_geometry(pairs, config)
    frozen = registration["threshold_frozen_before_confirmation"]
    gate = _confirmation_gate(rows, pairs, frozen, config, ambiguity, geometry)
    summary = {
        "registration_id": config["id"],
        "denominator": len(slots),
        "cost": panel_summary(rows),
        "panel_wall_s": time.monotonic() - started,
        "model_calls": 0,
        "cells": _by_cell(rows, ("condition", "q", "u")),
        "public_ambiguity": ambiguity,
        "observed_geometry": geometry,
        "gate": gate,
        "r1": {
            "status": "eligible_for_routed_replay"
            if gate["physical_r1_enabled"]
            else "not_started",
            "physical_requests_here": 0,
            "model_calls_here": 0,
        },
        "physical_evidence": [
            _physical_evidence(row, pair, config["control_hz"]) for row, pair in pairs
        ],
        "cases": rows,
    }
    atomic_json(directory / "summary.json", summary)
    return summary


def _confirmation_gate(rows, pairs, frozen, config, ambiguity, geometry) -> dict:
    probe = _probe_evidence(pairs, config)
    q = config["decision_trial"]
    feedback = config["common_feedback"]
    complete_slots = [
        row["slot"]
        for row, pair in pairs
        if _terminal(row, pair)
        and row["q"] == row.get("actual_q")
        and row["u"] == row.get("actual_u")
    ]
    evidence_complete = (
        len(complete_slots) == len(rows) and ambiguity["verified"] and geometry["verified"]
    )
    evidence_complete &= probe["expected_responses"] == probe["valid_responses"]
    feedback_paths = {
        trial: panel_summary([row for row in rows if row["q"] == trial and row["u"] == feedback])
        for trial in config["trials"]
    }
    feedback_gap = evidence_complete and all(
        cell["requests"] - cell["complete_successes"] >= 2 for cell in feedback_paths.values()
    )
    result = {
        "fixed_continuation_terminal_count": len(complete_slots),
        "incomplete_fixed_continuation_slots": sorted(
            {row["slot"] for row in rows} - set(complete_slots)
        ),
        "response": probe,
        "common_feedback": feedback_paths,
        "common_feedback_material_gap": feedback_gap,
        "frozen_source_threshold": frozen,
        "physical_r1_enabled": False,
    }
    if frozen["tree"] is None:
        negative = evidence_complete and not feedback_gap
        return dict(result, status="valid_negative" if negative else "no_frozen_source_route")
    tree = ShallowTree(**frozen["tree"])
    condition_to_u = {frozen["low_condition"]: tree.low, frozen["high_condition"]: tree.high}
    distances = [
        {
            "slot": row["slot"],
            "condition": row["condition"],
            "expected_control": condition_to_u[row["condition"]],
            "selected_control": tree.control(value),
            "distance_m": abs(value - tree.threshold),
        }
        for row in rows
        if row["q"] == q and (value := read_response(row)) is not None
    ]
    clears_margin = bool(distances) and all(
        value["selected_control"] == value["expected_control"]
        and value["distance_m"] >= frozen["margin_m"]
        for value in distances
    )
    specialists = [row for row in rows if row["q"] == q and row["u"] in tree.controls]
    win_rows = [row for row in specialists if condition_to_u[row["condition"]] == row["u"]]
    lose_rows = [row for row in specialists if condition_to_u[row["condition"]] != row["u"]]
    reciprocal = all(map(succeeded, win_rows)) and not any(map(succeeded, lose_rows))
    gap = None
    if len(probe["intervals_m"]) == 2:
        gap = (
            probe["intervals_m"][frozen["high_condition"]][0]
            - probe["intervals_m"][frozen["low_condition"]][1]
        )
    enabled = evidence_complete and reciprocal and feedback_gap and clears_margin
    status = "open" if enabled else "valid_negative" if evidence_complete else "evidence_incomplete"
    return dict(
        result,
        status=status,
        physical_r1_enabled=enabled,
        reciprocal_full_goal_advantages=reciprocal,
        matched_specialist_successes=panel_summary(win_rows),
        mismatched_specialist_successes=panel_summary(lose_rows),
        locked_threshold_assignments=distances,
        confirmation_interval_gap_m=gap,
        locked_threshold_clears_margin=clears_margin,
    )


def _replay_policies(development: dict, frozen: dict, config: dict) -> dict:
    fixed = [
        score
        for score in development["policies"]
        if score["supported"] and score["tree"]["threshold"] is None
    ]

    def rank(score):
        steps = score["steps_per_request_estimate"]
        return (
            score["constraint_estimate"],
            -score["full_success_estimate"],
            steps if steps is not None else math.inf,
        )

    labels = {"routed": ShallowTree(**frozen)}
    labels["best_source_fixed"] = ShallowTree(**min(fixed, key=rank)["tree"])
    labels["empty_feedback"] = ShallowTree("empty", config["common_feedback"])
    labels["same_probe_feedback"] = ShallowTree(config["decision_trial"], config["common_feedback"])
    distinct = {}
    for label, policy in labels.items():
        if policy in distinct:
            distinct[policy].append(label)
        else:
            distinct[policy] = [label]
    return {
        labels[0]: {"tree": asdict(policy), "aliases": labels, "frozen_source": _source(policy)}
        for policy, labels in distinct.items()
    }


def replay(confirmation: Path, directory: Path) -> dict:
    """Compare a frozen route to fixed controls in new measured full requests."""
    if (directory / "summary.json").is_file():
        raise ValueError("R1 E1 already closed; read its registered summary")
    source_summary = _read(confirmation / "summary.json")
    if not source_summary["gate"]["physical_r1_enabled"]:
        raise ValueError("Independent confirmation closed the R1 physical execution gate")
    registration = _read(confirmation / "registration.json")
    config = registration["config"]
    panel = config["r1"]["e1"]
    _install_backend(config)
    _verify_scene_lock(confirmation, config)
    geometry = _geometry(config, panel)
    if set(geometry["held_out"].values()) & {
        tuple(value) for value in registration["instances"]["held_out"].values()
    }:
        raise ValueError("R1 replay instances overlap confirmation instances")
    rows = _read_development(list(map(Path, registration["development_summaries"])), config)
    development = diagnose(
        [row for row, _ in rows],
        trials=config["trials"],
        controls=config["controls"],
        partition=config["source_partition"],
    )
    route = registration["threshold_frozen_before_confirmation"]["tree"]
    policies = _replay_policies(development, route, config)
    items = []
    policy_slots = defaultdict(list)
    for label, candidate in policies.items():
        tree = ShallowTree(**candidate["tree"])
        for seed, condition in product(panel["seeds"], config["conditions"]):
            slot = _request(config, panel, seed, condition, label, tree.q, tree.low)
            items.append((slot, candidate["frozen_source"]))
            policy_slots[label].append(slot.slot)
    schedule = [asdict(slot) for slot, _ in items]
    schedule_path = directory / "schedule.json"
    if directory.exists():
        if _read(schedule_path) != schedule:
            raise ValueError("R1 replay schedule differs from registered matched slots")
        for label, candidate in policies.items():
            path = directory / "frozen_sources" / f"{label}.py"
            if path.read_text() != candidate["frozen_source"]:
                raise ValueError(f"R1 replay source differs from registered policy {label}")
    else:
        (directory / "frozen_sources").mkdir(parents=True)
        for label, candidate in policies.items():
            path = directory / "frozen_sources" / f"{label}.py"
            path.write_text(candidate["frozen_source"], encoding="utf-8")
        atomic_json(
            directory / "registration.json",
            {
                "confirmation_summary": str((confirmation / "summary.json").resolve()),
                "instances": geometry,
                "denominator": len(items),
                "panel": panel,
                "policies": {
                    label: {
                        key: value for key, value in candidate.items() if key != "frozen_source"
                    }
                    for label, candidate in policies.items()
                },
                "model_calls": 0,
            },
        )
        atomic_json(schedule_path, schedule)
    started = time.monotonic()
    receipts = _execute(directory, items, panel["workers"])
    receipt_by_slot = {row["slot"]: row for row in receipts}
    pairs = {row["slot"]: _pair(directory, row) for row in receipts}
    comparisons = {}
    for label, slots in policy_slots.items():
        sample = [receipt_by_slot[slot] for slot in slots]
        comparisons[label] = {
            "aliases": policies[label]["aliases"],
            "outcome": panel_summary(sample),
            "by_condition": _by_cell(sample, ("condition",)),
            "actual_controls": dict(
                Counter(row["actual_u"] for row in sample if row.get("actual_u"))
            ),
            "physical_evidence": [
                _physical_evidence(row, pairs[row["slot"]], config["control_hz"]) for row in sample
            ],
        }
    routed = comparisons["routed"]
    actual_geometry = _observed_geometry([(row, pairs[row["slot"]]) for row in receipts], config)
    e2_enabled = (
        actual_geometry["verified"]
        and len(routed["actual_controls"]) == 2
        and routed["outcome"]["complete_successes"] == routed["outcome"]["requests"]
        and all(
            ShallowTree(**route).control(read_response(receipt_by_slot[slot]))
            == receipt_by_slot[slot].get("actual_u")
            for slot in policy_slots["routed"]
        )
        and all(_terminal(row, pairs[row["slot"]]) for row in receipts)
        and all(
            routed["outcome"]["complete_successes"] - fixed["outcome"]["complete_successes"] >= 2
            for label, fixed in comparisons.items()
            if label != "routed"
        )
    )
    summary = {
        "development_diagnostic": development,
        "denominator": len(items),
        "cost": panel_summary(receipts),
        "panel_wall_s": time.monotonic() - started,
        "model_calls": 0,
        "actual_geometry": actual_geometry,
        "physical_replays": comparisons,
        "e2_enabled": e2_enabled,
        "h3_enabled": False,
        "h3_status": "requires an actual compatible new continuation and matched donor evidence",
        "cases": receipts,
    }
    atomic_json(directory / "summary.json", summary)
    return summary


def main() -> int:
    """Run each preregistered stage from its saved inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    register = commands.add_parser("prepare", help="freeze source threshold and independent slots")
    register.add_argument("--config", type=Path, default=CONFIG)
    register.add_argument("--development", type=Path, nargs="+", required=True)
    cross = commands.add_parser("confirm", help="execute the registered independent crossing")
    diagnose_parser = commands.add_parser("e1", help="execute conditional matched physical replay")
    diagnose_parser.add_argument("--confirmation", type=Path, required=True)
    for command in (register, cross, diagnose_parser):
        command.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        registration = prepare(args.config, args.development, args.directory)
        status = registration["threshold_frozen_before_confirmation"]["status"]
        print(f"Registered {args.directory / 'registration.json'}. Source threshold {status}.")
    elif args.command == "confirm":
        result = confirm(args.directory)
        print(f"Confirmation {args.directory / 'summary.json'}. Gate {result['gate']['status']}.")
    else:
        result = replay(args.confirmation, args.directory)
        print(f"R1 E1 {args.directory / 'summary.json'}. E2 eligible {result['e2_enabled']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
