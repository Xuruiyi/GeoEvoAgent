"""Register, execute and adjudicate the capped forked-stop Robosuite pilot."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
from itertools import product
import json
import math
import os
from pathlib import Path
import time

from cap_harness.artifacts import atomic_json
from geoevo.batch2_protocol import _pair, _physical_evidence, _public_ambiguity
from geoevo.experiments import ExperimentRequest, collect_pairs
from geoevo.r1 import panel_summary, read_response, succeeded

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/geoevo/stop-screen.json"
STAGES = ("development-1", "development-2", "confirmation")
WORKER_MODULE = "geoevo.stop_scene"
SIGNS = {"negative": -1, "positive": 1}
BACKOFF_PHASES = {"u_backoff", "u_recenter"}
RECOVERY_PHASES = BACKOFF_PHASES | {"u_reprobe_approach", "u_reprobe_pulse", "u_reprobe_offload"}
SOURCES = (
    "stop_scene.py",
    "stop_program.py",
    "stop_screen.py",
    "experiments.py",
    "robosuite_bridge.py",
    "constraint_scene.py",
    "r0.py",
    "slider_program.py",
)


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _slot_specs(config: dict, stage: str, override: list | None) -> list:
    if stage == STAGES[0]:
        return config["development_wave_1"]
    if stage == STAGES[1]:
        return config["development_wave_2"] if override is None else override
    return [
        (path, int(seed), condition, identity["q"], identity["u"])
        for seed, condition, path in product(
            config["geometry"]["confirmation"], config["conditions"], config["paths"]
        )
        for identity in (config["paths"][path],)
    ]


def _request(config: dict, stage: str, version: str, slot: int, spec: list) -> ExperimentRequest:
    path, seed, condition, q, u = spec
    partition = "confirmation" if stage == STAGES[2] else "development"
    if (
        str(seed) not in config["geometry"][partition]
        or condition not in config["conditions"]
        or q not in {"empty", "nudge"}
        or u not in {"feedback", "routed", "force_negative", "force_positive"}
        or path not in {"strong", "matched", "stress", "paired", "routed"}
    ):
        raise ValueError(f"Invalid slot assignment {spec}")
    return ExperimentRequest(
        slot=f"{slot:02d}-{path}-{seed}-{condition}",
        seed=seed,
        partition=partition,
        condition=condition,
        goal=config["goal"],
        q=q,
        u=u,
        version=version,
        sampling={"path": path, "allocation": "fixed", "p_q": None, "p_u": None},
        **config["slot_budget"],
    )


def _stage_rows(directory: Path) -> list[tuple[dict, dict]]:
    summary = _read(directory / "summary.json")
    return [(row, _pair(directory, row)) for row in summary["cases"]]


def _compatible_source(directory: Path, version: str) -> bool:
    if _read(directory / "registration.json")["version"] != version:
        return False
    return all(
        (directory / "frozen_sources" / name).read_bytes()
        == Path(__file__).with_name(name).read_bytes()
        for name in SOURCES
        if name != "stop_screen.py"
    )


def _public_entries(root: Path, rows: list[tuple[dict, dict]]) -> dict:
    # Existing batch2 checks public context, camera/robot fields, pixels and prefix actions.
    return _public_ambiguity(root, rows)


def _development_entries(root: Path, rows: list[tuple[dict, dict]], config: dict) -> dict:
    # Two source seeds can name physically identical reset locations.
    groups = {}
    records = []
    for row, pair in rows:
        if pair:
            offset = tuple(config["geometry"]["development"][str(row["seed"])])
            seed = groups.setdefault(offset, row["seed"])
            records.append(({**row, "seed": seed}, pair))
    result = _public_entries(root, records)
    result["geometry_aliases_by_first_seed"] = {
        str(seed): list(offset) for offset, seed in groups.items()
    }
    return result


def _episode_rows(root: Path, stages: list[str]) -> list[tuple[dict, dict]]:
    return [
        (
            {
                **row,
                "stage": stage,
                "run_dir": str(Path(stage) / row["run_dir"]) if row.get("run_dir") else None,
            },
            pair,
        )
        for stage in stages
        for row, pair in _stage_rows(root / stage)
    ]


def _clean_goal(row: dict, pair: dict) -> bool:
    final = pair.get("host_evaluation", {}).get("final", {})
    return (
        succeeded(row)
        and row.get("actual_q") == row["q"]
        and row.get("actual_u") == row["u"]
        and final.get("successor_complete") is True
        and final.get("first_gripper_contact_step") is not None
    )


def _path(row: dict) -> str:
    return row.get("sampling", {}).get("path")


def _geometry(rows: list[tuple[dict, dict]], config: dict) -> dict:
    expected_by_seed = {}
    observed_by_slot = {}
    world_positions = {}
    mismatches = []
    x, y = config["geometry"]["base_slider_world_xy_m"]
    for row, pair in rows:
        seed = str(row["seed"])
        dx, dy = config["geometry"][row["partition"]][seed]
        expected = [x + dx, y + dy]
        initial = pair.get("host_evaluation", {}).get("initial", {})
        actual = initial.get("slider_start_world_xy_m")
        position = initial.get("slider_world_xy_m")
        expected_by_seed[seed] = expected
        observed_by_slot[row["slot"]] = actual
        world_positions[row["slot"]] = position
        if any(
            coordinate is None
            or len(coordinate) != 2
            or any(
                not math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12)
                for a, b in zip(coordinate, expected, strict=True)
            )
            for coordinate in (actual, position)
        ):
            mismatches.append(row["slot"])
    return {
        "expected_slider_world_xy_m_by_seed": expected_by_seed,
        "observed_slider_world_xy_m_by_slot": observed_by_slot,
        "observed_reset_body_world_xy_m_by_slot": world_positions,
        "mismatched_slots": mismatches,
        "verified": bool(rows) and not mismatches,
    }


def _source_stress(rows: list[tuple[dict, dict]], config, admit_natural_stop: bool) -> list[dict]:
    result = []
    for row, pair in rows:
        role = _path(row)
        if role != "stress" and (not admit_natural_stop or role != "strong"):
            continue
        endpoint = pair.get("host_evaluation", {}).get("final", {})
        diagnosis = pair.get("public_policy_diagnostics") or {}
        wrong = endpoint.get("first_wrong_contact_step")
        recovery = endpoint.get("wrong_branch_backoff_m")
        unload = endpoint.get("first_wrong_unload_step")
        events = diagnosis.get("control_events", ())
        hz = config["control_hz"]
        stop_during = next(
            (
                event["phase"]
                for event in events
                if event["phase"] in {"u_commit", "u_stroke"}
                and event.get("end_s") is not None
                and wrong is not None
                and round(event["start_s"] * hz) < wrong <= round(event["end_s"] * hz)
            ),
            None,
        )
        recovery_start_s = diagnosis.get("recovery_start_s")
        references = [
            reference
            for reference, ref_pair in rows
            if _path(reference) == "strong"
            and reference["condition"] == row["condition"]
            and _clean_goal(reference, ref_pair)
            and ref_pair["host_evaluation"]["final"].get("first_wrong_contact_step") is None
        ]
        reference = min(references, key=lambda value: value["steps_executed"], default=None)
        delta = (
            row["steps_executed"] - reference["steps_executed"]
            if reference and row.get("steps_executed") is not None
            else None
        )
        reached = row.get("u_started") is True and row.get("actual_u") == row["u"]
        terminal_physical_failure = (
            row.get("status") == "completed"
            and row.get("program_ok") is True
            and row.get("environment_closed") is True
            and not row.get("constraints")
            and not row.get("finalization_errors")
            and pair.get("public_samples", {}).get("after_u") is not None
            and (
                endpoint.get("successor_complete") is False or endpoint.get("slider_open") is False
            )
        )
        observed_recovery = (
            diagnosis.get("recovery_started") is True
            and isinstance(recovery, (int, float))
            and recovery > 0
            and recovery_start_s is not None
            and unload is not None
            and wrong is not None
            and wrong <= round(recovery_start_s * hz) <= unload
            and any(
                event.get("phase") == "u_backoff" and event.get("steps", 0) > 0 for event in events
            )
        )
        physical_stop = (
            reached
            and stop_during is not None
            and endpoint.get("wrong_stop_steps", 0) > 0
            and endpoint.get("max_wrong_stop_normal_force_n", 0) > 0
            and diagnosis.get("first_commit_direction") == -SIGNS[row["condition"]]
        )
        cost = (
            observed_recovery
            and delta is not None
            and row.get("status") == "completed"
            and not row.get("finalization_errors")
            and delta >= config["minimum_control_step_difference"]
        )
        backoff_steps = sum(event["steps"] for event in events if event["phase"] in BACKOFF_PHASES)
        natural_cost = (
            role == "strong"
            and observed_recovery
            and _clean_goal(row, pair)
            and backoff_steps >= config["minimum_control_step_difference"]
        )
        deliberate_cost = role == "stress" and reference and (cost or terminal_physical_failure)
        result.append(
            {
                "stress_slot": row["slot"],
                "evidence_role": "intentional_wrong_commitment"
                if role == "stress"
                else "natural_wrong_commitment_in_source_feedback",
                "stage": row["stage"],
                "reference_slot": reference["slot"] if reference else None,
                "wrong_first_commit_and_physical_stop": physical_stop,
                "observed_recovery_and_backoff": observed_recovery,
                "physical_open_or_successor_failed_after_stop": terminal_physical_failure
                and physical_stop,
                "total_step_overhead": delta,
                "first_native_stop_contact_step": wrong,
                "native_stop_during_public_phase": stop_during,
                "first_native_unload_step": unload,
                "native_wrong_branch_backoff_m": recovery,
                "backoff_and_recenter_action_steps": backoff_steps if events else None,
                "recovery_action_steps": sum(
                    event["steps"] for event in events if event["phase"] in RECOVERY_PHASES
                )
                if events
                else None,
                "qualified": bool(physical_stop and (deliberate_cost or natural_cost)),
            }
        )
    return result


def _response(row: dict, pair: dict, control_hz: int) -> float | None:
    diagnosis = pair.get("public_policy_diagnostics") or {}
    endpoint = pair.get("host_evaluation", {}).get("final", {})
    before = diagnosis.get("before_q_center_m")
    after = diagnosis.get("after_q_center_m")
    end_s = pair.get("public_samples", {}).get("after_q", {}).get("timestamp_s")
    stop = endpoint.get("first_wrong_contact_step")
    if (
        row["q"] == "nudge"
        and before is not None
        and after is not None
        and after[0] - before[0] >= 0.006
        and diagnosis.get("q_elapsed_s", 0) > 0
        and end_s is not None
        and (stop is None or stop > round(end_s * control_hz))
    ):
        return read_response(row)
    return None


def _calibrate(root: Path, stages: list[str], config: dict, version: str) -> dict:
    usable = [stage for stage in stages if _compatible_source(root / stage, version)]
    rows = _episode_rows(root, usable)
    amendment = (
        _read(root / STAGES[1] / "registration.json").get("development_gate_amendment") or {}
    )
    admit_natural_stop = amendment.get("admit_natural_stop_on_unchanged_scene") is True
    calibration_paths = {"paired", "routed"} if admit_natural_stop else {"matched"}
    calibration_rows = [(row, pair) for row, pair in rows if _path(row) in calibration_paths]
    matched = [
        (row, pair)
        for row, pair in calibration_rows
        if _clean_goal(row, pair)
        and (pair.get("public_policy_diagnostics") or {}).get("first_commit_direction")
        == SIGNS[row["condition"]]
    ]
    probe = [
        (row, response, pair.get("readout_resolution_m"))
        for row, pair in calibration_rows
        if (response := _response(row, pair, config["control_hz"])) is not None
    ]
    by_condition = {
        condition: [value for row, value, _ in probe if row["condition"] == condition]
        for condition in config["conditions"]
    }
    pixels = [
        value
        for _, _, value in probe
        if isinstance(value, (int, float)) and math.isfinite(value) and value > 0
    ]
    probe_offsets = {
        tuple(config["geometry"]["development"][str(row["seed"])]) for row, _, _ in probe
    }
    repeated = (
        all(len(values) >= 2 for values in by_condition.values())
        and len(pixels) == len(probe)
        and len(probe_offsets) == 1
    )
    bounds = {key: [min(values), max(values)] for key, values in by_condition.items() if values}
    lower = bounds.get("negative")
    upper = bounds.get("positive")
    gap = upper[0] - lower[1] if repeated else None
    span = max((end - start for start, end in bounds.values()), default=None)
    margin = max(2 * span, *pixels) if repeated else None
    threshold = lower[1] + gap / 2 if repeated else None
    entry = _development_entries(root, rows, config)
    geometry = _geometry(rows, config)
    mechanism_stages = (
        [
            stage
            for stage in stages
            if all(
                (root / stage / "frozen_sources" / name).read_bytes()
                == Path(__file__).with_name(name).read_bytes()
                for name in ("stop_scene.py", "robosuite_bridge.py", "constraint_scene.py")
            )
        ]
        if admit_natural_stop
        else usable
    )
    mechanism_rows = _episode_rows(root, mechanism_stages)
    mechanism_geometry = _geometry(mechanism_rows, config)
    mechanism_entry = _development_entries(root, mechanism_rows, config)
    stress = _source_stress(mechanism_rows, config, admit_natural_stop)
    clean_count = Counter(row["condition"] for row, _ in matched)
    ok = bool(
        repeated
        and gap > 2 * margin
        and entry["verified"]
        and geometry["verified"]
        and mechanism_geometry["verified"]
        and mechanism_entry["verified"]
        and all(clean_count[condition] >= 1 for condition in config["conditions"])
        and any(item["qualified"] for item in stress)
    )
    return {
        "eligible": ok,
        "compatible_stages": usable,
        "incompatible_stages": [stage for stage in stages if stage not in usable],
        "compatible_physics_stages": mechanism_stages,
        "source_run_ids": [row.get("run_id") for row, _ in rows],
        "matched_clean_request_counts": dict(clean_count),
        "development_gate_amendment": amendment,
        "probe_responses_m": by_condition,
        "intervals_m": bounds,
        "gap_m": gap,
        "worst_same_condition_span_m": span,
        "worst_pixel_resolution_m": max(pixels, default=None),
        "margin_m": margin,
        "threshold_m": threshold,
        "public_entry": entry,
        "geometry": geometry,
        "physical_evidence_geometry": mechanism_geometry,
        "physical_evidence_public_entry": mechanism_entry,
        "stress": stress,
    }


def _verify_only_assignment(first: str, second: str, assignment: str) -> None:
    def normalized(source: str) -> str:
        tree = ast.parse(source)
        (assign,) = [
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == assignment for target in node.targets
            )
        ]
        assign.value = ast.Constant(assignment)
        return ast.dump(tree)

    if normalized(first) != normalized(second):
        raise ValueError(f"Registered matched policies must differ only in {assignment}")


def prepare(
    root: Path, stage: str, version: str, override_path: Path | None = None, *, workers: int = 4
) -> dict:
    from geoevo.stop_program import make_program
    from geoevo.stop_scene import TASK, geometry_offset

    config = _read(CONFIG)
    directory = root / stage
    preceding = list(STAGES[: STAGES.index(stage)])
    campaign_prepared = [item for item in STAGES if (root / item / "registration.json").is_file()]
    if directory.exists() or campaign_prepared != preceding:
        raise ValueError(f"Expected fresh {stage} after existing stages {preceding}")
    if any(not (root / item / "summary.json").is_file() for item in preceding):
        raise ValueError("Preceding stages must have terminal summaries")
    if preceding and config != _read(root / STAGES[0] / "registration.json")["config"]:
        raise ValueError("Campaign analysis and budget configuration changed")
    if override_path and stage != STAGES[1]:
        raise ValueError("Only as-yet unregistered wave 2 slots may be reallocated")
    override = _read(override_path) if override_path else None
    amendment = override.get("development_gate_amendment") if override else None
    specs = _slot_specs(config, stage, override["slots"] if override else None)
    phase = "confirmation" if stage == STAGES[2] else "development"
    expected_offsets = config["geometry"][phase]
    for seed, expected in expected_offsets.items():
        if tuple(expected) != geometry_offset(int(seed)):
            raise ValueError(f"Configured and live geometry differ for seed {seed}")
    if len({tuple(value) for value in config["geometry"]["confirmation"].values()}) != 2:
        raise ValueError("The two confirmation geometries must be distinct")
    if set(map(tuple, config["geometry"]["development"].values())) & set(
        map(tuple, config["geometry"]["confirmation"].values())
    ):
        raise ValueError("Held-out geometry overlaps development")
    used = sum(len(_read(root / item / "schedule.json")) for item in preceding)
    total = len(specs) if stage == STAGES[2] else used + len(specs)
    actual_cap = 12 if stage == STAGES[2] else 8
    if not specs or total > min(actual_cap, config[f"{phase}_cap"]):
        raise ValueError("Slot budget exceeded or empty stage")
    if stage == STAGES[2] and len(specs) != 12:
        raise ValueError("Confirmation requires the full twelve-slot crossing")
    if override and (len(specs) > 4 or not override.get("reason")):
        raise ValueError("Register at most four targeted wave 2 slots with their reason")
    slots = [
        _request(config, stage, version, index, spec)
        for index, spec in enumerate(specs, 1 + (used if phase == "development" else 0))
    ]
    fit = _calibrate(root, preceding, config, version) if stage == STAGES[2] else None
    policies = {}
    if fit is None or fit["eligible"]:
        for slot in slots:
            key = f"{slot.q}-{slot.u}"
            policies[key] = make_program(
                slot.q,
                slot.u,
                threshold_m=fit["threshold_m"] if fit else 0.0,
                margin_m=fit["margin_m"] if fit else 0.0,
            )
        if stage == STAGES[2]:
            _verify_only_assignment(
                policies["empty-feedback"], policies["nudge-feedback"], "selected_q"
            )
        if amendment:
            _verify_only_assignment(
                policies["nudge-feedback"], policies["nudge-routed"], "selected_u"
            )
        for key, source in policies.items():
            compile(source, f"stop-screen/{key}.py", "exec")
    directory.mkdir(parents=True)
    sources = directory / "frozen_sources"
    sources.mkdir()
    for name in SOURCES:
        (sources / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    for key, source in policies.items():
        (sources / f"{key}.py").write_text(source, encoding="utf-8")
    registration = {
        "config": config,
        "task": TASK.task_ref,
        "version": version,
        "stage": stage,
        "workers": workers,
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "denominator": len(slots) if policies else 0,
        "pending_confirmation_design_slots": len(slots) if not policies else None,
        "targeted_wave_reason": override.get("reason") if override else None,
        "development_gate_amendment": amendment,
        "threshold_frozen_from_development": fit,
        "model_calls": 0,
    }
    atomic_json(directory / "schedule.json", [asdict(slot) for slot in slots] if policies else [])
    atomic_json(directory / "registration.json", registration)
    if not policies:
        atomic_json(
            directory / "summary.json",
            {
                "status": "confirmation_not_opened",
                "denominator": 0,
                "threshold_frozen_from_development": fit,
                "cost": panel_summary([]),
                "model_calls": 0,
                "cases": [],
            },
        )
        summarize(root)
    return registration


def _execution_evidence(directory: Path, row: dict, pair: dict, control_hz: int) -> dict:
    result = _physical_evidence(row, pair, control_hz)
    diagnosis = pair.get("public_policy_diagnostics") or {}
    events = diagnosis.get("control_events", ())
    known_events = "control_events" in diagnosis
    phases = {
        "explicit_q_steps": lambda phase: phase.startswith("q_"),
        "feedback_probe_steps": lambda phase: phase.startswith("u_probe_"),
        "recovery_steps": lambda phase: phase in RECOVERY_PHASES,
        "successor_steps": lambda phase: phase == "u_lift",
    }
    for name, includes in phases.items():
        result[name] = (
            sum(event["steps"] for event in events if includes(event["phase"]))
            if known_events
            else None
        )
    endpoint = result["host_endpoint"] or {}
    result.update(
        attempted=(directory / row["slot"] / "request.json").is_file(),
        reset_completed=bool(
            row.get("run_dir") and (directory / row["run_dir"] / "episode/reset.json").is_file()
        ),
        worker_stderr=f"{row['slot']}/worker.stderr"
        if (directory / row["slot"] / "worker.stderr").is_file()
        else None,
        reached_control=row.get("u_started"),
        successor_started=diagnosis.get("lift_started"),
        successor_completed=endpoint.get("successor_complete"),
        total_control_steps=row.get("steps_executed"),
        constraints=row.get("constraints", []),
        failure_reason=row.get("failure_reason"),
    )
    return result


def _paired_effect(rows, config, effect, reference) -> dict:
    cells = {(row["seed"], row["condition"], _path(row)): (row, pair) for row, pair in rows}
    paired = []
    for seed, condition in product(config["geometry"]["confirmation"], config["conditions"]):
        baseline, baseline_pair = cells[int(seed), condition, reference]
        path, path_pair = cells[int(seed), condition, effect]
        baseline_success = _clean_goal(baseline, baseline_pair)
        path_success = _clean_goal(path, path_pair)
        steps = (
            baseline["steps_executed"] - path["steps_executed"]
            if baseline.get("steps_executed") is not None and path.get("steps_executed") is not None
            else None
        )
        paired.append(
            {
                "seed": int(seed),
                "condition": condition,
                "reference_slot": baseline["slot"],
                "candidate_slot": path["slot"],
                "reference_success": baseline_success,
                "candidate_success": path_success,
                "reference_constraints": baseline.get("constraints", []),
                "candidate_constraints": path.get("constraints", []),
                "steps_saved_including_q": steps,
            }
        )
    gains = [row for row in paired if row["candidate_success"] and not row["reference_success"]]
    losses = [row for row in paired if row["reference_success"] and not row["candidate_success"]]
    added_constraints = any(
        set(row["candidate_constraints"]) - set(row["reference_constraints"]) for row in paired
    )
    minimum = config["minimum_control_step_difference"]
    completed_pair_costs = [
        row["steps_saved_including_q"]
        for row in paired
        if row["reference_success"]
        and row["candidate_success"]
        and row["steps_saved_including_q"] is not None
    ]
    cost_geometry = {
        row["seed"]
        for row in paired
        if row["reference_success"]
        and row["candidate_success"]
        and row["steps_saved_including_q"] is not None
        and row["steps_saved_including_q"] >= minimum
    }
    return {
        "candidate": effect,
        "reference": reference,
        "pairs": paired,
        "success_gains": len(gains),
        "success_losses": len(losses),
        "added_constraints": added_constraints,
        "mean_steps_saved_in_completed_pairs": (
            sum(completed_pair_costs) / len(completed_pair_costs) if completed_pair_costs else None
        ),
        "material_success_difference": (
            not losses and not added_constraints and len({row["seed"] for row in gains}) == 2
        ),
        "material_equal_success_cost_difference": (
            len(completed_pair_costs) == len(paired)
            and not added_constraints
            and len(cost_geometry) == 2
            and sum(completed_pair_costs) >= minimum * len(paired)
        ),
    }


def _confirmation(directory: Path, rows, config: dict, fit: dict) -> dict:
    entry = _public_entries(directory, rows)
    geometry = _geometry(rows, config)
    primary_rows = [(row, pair) for row, pair in rows if _path(row) in {"strong", "paired"}]
    primary_entry = _public_entries(directory, primary_rows)
    primary_geometry = _geometry(primary_rows, config)
    readout = []
    route_success = []
    route_leaves = set()

    def complete(records):
        return all(
            row.get("status") == "completed"
            and row.get("u_started") is True
            and row["u"] == row.get("actual_u")
            and row["q"] == row.get("actual_q")
            and row.get("environment_closed") is True
            and not row.get("finalization_errors")
            and not row.get("constraints")
            and pair.get("host_evaluation", {}).get("final") is not None
            and pair.get("public_samples", {}).get("after_u") is not None
            for row, pair in records
        )

    independent_evidence_complete = complete(rows)
    primary_evidence_complete = complete(primary_rows)
    for row, pair in rows:
        if row["q"] == "nudge":
            measured = _response(row, pair, config["control_hz"])
            direction = SIGNS[row["condition"]]
            clearance = (
                direction * (measured - fit["threshold_m"]) if measured is not None else None
            )
            readout.append(
                {
                    "slot": row["slot"],
                    "path": _path(row),
                    "response_m": measured,
                    "locked_margin_clearance_m": clearance,
                    "passes": clearance is not None and clearance > fit["margin_m"],
                }
            )
        if _path(row) == "routed":
            diagnosis = pair.get("public_policy_diagnostics") or {}
            sign = SIGNS[row["condition"]]
            branch = diagnosis.get("routed_direction")
            if (
                sign == branch
                and diagnosis.get("first_commit_direction") == sign
                and _clean_goal(row, pair)
            ):
                route_leaves.add(sign)
                route_success.append(row["slot"])
    comparisons = {
        "paired_vs_strong": _paired_effect(rows, config, "paired", "strong"),
        "routed_vs_strong": _paired_effect(rows, config, "routed", "strong"),
        "routed_vs_paired": _paired_effect(rows, config, "routed", "paired"),
    }
    primary_readout = [item for item in readout if item["path"] == "paired"]
    primary_qualified = bool(
        primary_evidence_complete
        and primary_entry["verified"]
        and primary_geometry["verified"]
        and len(primary_readout) == 4
        and all(item["passes"] for item in primary_readout)
    )
    routed_qualified = bool(
        independent_evidence_complete
        and entry["verified"]
        and geometry["verified"]
        and len(readout) == 8
        and all(item["passes"] for item in readout)
        and len(route_success) == 4
        and route_leaves == {-1, 1}
    )
    improved = {
        key: compare["material_success_difference"]
        or compare["material_equal_success_cost_difference"]
        for key, compare in comparisons.items()
    }
    same_u_advantage = primary_qualified and improved["paired_vs_strong"]
    routed_increment = routed_qualified and improved["routed_vs_paired"]
    routed_advantage = routed_increment and improved["routed_vs_strong"]
    strong_clean = sum(
        _clean_goal(row, pair) for row, pair in primary_rows if _path(row) == "strong"
    )
    if same_u_advantage:
        status = "same_u_trial_advantage_supported"
    elif routed_advantage:
        status = "routed_advantage_supported"
    elif primary_qualified and routed_qualified and strong_clean == 4:
        status = "clean_strong_coverage_no_material_benefit"
    else:
        status = "independent_gate_incomplete_or_failed"
    return {
        "status": status,
        "public_entry": entry,
        "geometry": geometry,
        "primary_public_entry": primary_entry,
        "primary_geometry": primary_geometry,
        "independent_evidence_complete": independent_evidence_complete,
        "primary_evidence_complete": primary_evidence_complete,
        "primary_qualified": primary_qualified,
        "strong_clean_successes": strong_clean,
        "same_u_trial_advantage": same_u_advantage,
        "routed_qualified": routed_qualified,
        "routed_incremental_advantage": routed_increment,
        "routed_advantage_vs_both_feedback_paths": routed_advantage,
        "readout": readout,
        "routed_clean_correct_leaf_slots": route_success,
        "routed_leaves": sorted(route_leaves),
        "comparisons": comparisons,
    }


def _execute(directory: Path, workers: int, registration: dict) -> dict:
    stage = registration["stage"]
    config = registration["config"]
    if registration.get("workers", workers) != workers:
        raise ValueError("Use the preregistered worker count")
    if (
        not _compatible_source(directory, registration["version"])
        or (directory / "frozen_sources/stop_screen.py").read_bytes() != Path(__file__).read_bytes()
    ):
        raise ValueError("Live stage sources differ from preregistered sources")
    os.environ.pop("EGL_PLATFORM", None)
    os.environ.update(config["backend_environment"])
    slots = [ExperimentRequest(**item) for item in _read(directory / "schedule.json")]
    pending = [
        (
            slot,
            (directory / f"frozen_sources/{slot.q}-{slot.u}.py").read_text(encoding="utf-8"),
        )
        for slot in slots
        if not (directory / slot.slot).exists()
    ]
    started = time.monotonic()
    host_error = None
    if pending:
        try:
            collect_pairs(pending, directory, workers=workers, worker_module=WORKER_MODULE)
        except OSError as exc:
            host_error = f"{type(exc).__name__}: {exc}"
    rows = []
    physical = []
    for slot in slots:
        receipt = directory / slot.slot / "receipt.json"
        row = (
            _read(receipt)
            if receipt.is_file()
            else {
                **asdict(slot),
                "status": "missing_evidence",
                "task_success": False,
                "failure_reason": host_error or "interrupted_without_receipt",
                "constraints": [],
            }
        )
        pair = _pair(directory, row)
        rows.append((row, pair))
        physical.append(_execution_evidence(directory, row, pair, config["control_hz"]))
    stage_rows = [row for row, _ in rows]
    costs_by_path = {
        path: panel_summary([row for row in stage_rows if _path(row) == path])
        for path in dict.fromkeys(_path(row) for row in stage_rows)
    }
    summary = {
        "registration_id": config["id"],
        "version": registration["version"],
        "status": "stage_closed",
        "denominator": len(slots),
        "cost": panel_summary(stage_rows),
        "cost_by_path": costs_by_path,
        "cost_by_condition": {
            condition: panel_summary([row for row in stage_rows if row["condition"] == condition])
            for condition in config["conditions"]
        },
        "worker_slots_attempted": sum(item["attempted"] for item in physical),
        "resets_completed": sum(item["reset_completed"] for item in physical),
        "panel_wall_s": time.monotonic() - started,
        "model_calls": 0,
        "physical_evidence": physical,
        "cases": stage_rows,
    }
    if stage == STAGES[2]:
        fit = registration["threshold_frozen_from_development"]
        summary["threshold_frozen_from_development"] = fit
        summary["assessment"] = _confirmation(directory, rows, config, fit)
    atomic_json(directory / "summary.json", summary)
    return summary


def summarize(root: Path) -> dict:
    stages = {
        stage: _read(root / stage / "summary.json")
        for stage in STAGES
        if (root / stage / "summary.json").is_file()
    }
    slots = [row for item in stages.values() for row in item["cases"]]
    total = {
        "status": (
            stages[STAGES[2]].get("assessment", {}).get("status", stages[STAGES[2]]["status"])
            if STAGES[2] in stages
            else "development"
        ),
        "development_assigned": sum(
            item["denominator"] for stage, item in stages.items() if stage != STAGES[2]
        ),
        "confirmation_assigned": stages.get(STAGES[2], {}).get("denominator", 0),
        "worker_slots_attempted": sum(
            item.get("worker_slots_attempted", 0) for item in stages.values()
        ),
        "resets_completed": sum(item.get("resets_completed", 0) for item in stages.values()),
        "stage_wall_s_sum": sum(item.get("panel_wall_s", 0) for item in stages.values()),
        "cost": panel_summary(slots),
        "model_calls": 0,
        "stage_summaries": {stage: f"{stage}/summary.json" for stage in stages},
    }
    atomic_json(root / "summary.json", total)
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--directory", type=Path, default=ROOT / "outputs/stop-screen")
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--version", default="stop-screen-v1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--targeted-wave", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("At least one worker is required")
    if args.targeted_wave and args.action != "prepare":
        parser.error("Targeted slots are registered before running")
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "prepare":
            registration = prepare(
                root, args.stage, args.version, args.targeted_wave, workers=args.workers
            )
            print(f"{root / args.stage / 'registration.json'}: {registration['denominator']} slots")
        else:
            directory = root / args.stage
            registration = _read(directory / "registration.json")
            if (directory / "summary.json").is_file():
                raise ValueError("Stage already closed; review its summary")
            _execute(directory, args.workers, registration)
            total = summarize(root)
            print(json.dumps(total, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
