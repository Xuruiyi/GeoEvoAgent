"""Register, dispatch and independently read the dual-stiffness button panel."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path

from cap_harness.artifacts import atomic_json
from cap_harness.robosuite.registry import RobosuiteTaskRegistry
from cap_harness.runtime import _ProgramValidator
from geoevo import button_qualification_policy as policy
from geoevo import button_qualification_score as scoring
from geoevo import experiments, m3_task, open_budget
from geoevo.decision_window_b3 import LIMITS as WORKER_LIMITS
from geoevo.decision_window_b3 import _jsonl, _save
from geoevo.decision_window_b3_score import NATIVE, TRACE, NativeReadback
from geoevo.evaluation import _runtime
from geoevo.frozen_request import REGISTRATION as HOST_REQUESTS
from geoevo.frozen_request import _reconcile
from geoevo.h3_retainer import check_prior_seeds
from geoevo.m3_report import verified_rollout
from geoevo.m3_supplement import read, write_frozen
from geoevo.open_compare import _live_worker
from geoevo.open_pilot import _stage_lock

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs/geoevo/button-qualification-batch4.json"
FORMAL = REPO / "outputs/m3-admission/registration/v6/m3-admission.json"
ARCHIVED_I = REPO / "outputs/gate-access-program/f/frozen-source/nudge.py"
ARCHIVED_RUNTIME = REPO / "outputs/gate-access-program/f/runtime.json"
WORKER = "geoevo.button_qualification"
VERSION = "button-qualification-v6-plant-v1"
PROXY_VERSION = "button-qualification-v6-plant-hand-velocity-v2"
STOP_VERSION = "button-qualification-v6-plant-public-stop-v3"
GOAL = "open_press_release_9_to_15mm"
TASK = replace(m3_task.TASK, language=(
    "Open the red slider at least 75 mm. With the slider open, press the exposed blue button at least 9 mm "
    "without ever exceeding 15 mm of actual travel. Let the button return within 1 mm of rest and lift clear "
    "of the button and slider while leaving the slider open. The request allows 500 control steps and 150 seconds."
))
SLOTS = {"calibration": 4, "development": 8, "confirmation": 16}
DIAGNOSTIC = "diagnostic"
SLOT_LIMITS = {"max_steps": 500, "timeout_s": 150}
ZERO_USAGE = dict.fromkeys(("experiment_actor_entries", "input", "output", "probes", "real_robot_runs", "facility_recovery", "new_paid_services"), 0)
LIMITS = {"physical_launches": 28, "control_steps": 14000, "worker_seconds": 4200, **ZERO_USAGE}
FROZEN_MODULES = (
    "button_qualification.py", "button_qualification_policy.py", "button_qualification_score.py", "m3_task.py",
    "m3_task_policy.py", "decision_window_b3_score.py", "experiments.py", "robosuite_bridge.py",
    "slider_program.py", "r0.py", "button_proxy_diagnosis.py",
)
TERMINAL = {"compliant", "failed", "violation", "limit"}


def _program_for(request):
    return "I" if request.u == "waypoints" else request.u


def _slots(config):
    return {DIAGNOSTIC: 8} if config.get("diagnostic") else SLOTS


def _limits(config):
    launches = sum(_slots(config).values())
    return {"physical_launches": launches, "control_steps": launches * SLOT_LIMITS["max_steps"],
            "worker_seconds": launches * SLOT_LIMITS["timeout_s"], **ZERO_USAGE}


def _frozen_modules(config):
    if config.get("diagnostic") or config.get("estimator") in policy.STOP_ESTIMATORS:
        return (*FROZEN_MODULES, "button_deep_diagnosis.py")
    return FROZEN_MODULES


def _stop_estimator(config, program):
    if program == "I":
        return None
    estimator = policy.DIAGNOSTIC_ESTIMATORS.get(program, config.get("estimator"))
    return estimator if estimator in policy.STOP_ESTIMATORS else None


def _schedule(config: dict) -> list[dict]:
    layouts = config["layouts"]
    slots = _slots(config)
    estimator = config.get("estimator")
    diagnostic = config.get("diagnostic")
    if estimator not in (None, policy.PUBLIC_PROXY, *policy.STOP_ESTIMATORS) or (diagnostic and estimator):
        raise ValueError("Unknown frozen button estimator")
    seeds = [seed for stage in slots for seed in layouts[stage]]
    if (set(layouts) != set(slots) or len(seeds) != len(set(seeds))
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or tuple(len(layouts[stage]) for stage in slots) != ((2,) if diagnostic else (2, 1, 2))):
        raise ValueError("Button stages require independent, disjoint registered layouts")
    version = (STOP_VERSION if diagnostic or estimator in policy.STOP_ESTIMATORS else
               PROXY_VERSION if estimator else VERSION)
    schedule = []
    for stage, options in slots.items():
        programs = (policy.DIAGNOSTIC_PROGRAMS if diagnostic else
                    (policy.CALIBRATOR,) if stage == "calibration" else policy.PROGRAMS)
        stage_start = len(schedule)
        for index, seed in enumerate(layouts[stage]):
            for offset, program in enumerate(programs[index:] + programs[:index]):
                side = (index + offset) % 2
                for condition in m3_task.CONDITIONS[side:] + m3_task.CONDITIONS[:side]:
                    schedule.append(experiments.ExperimentRequest(
                        slot=f"{seed}-{condition}-{program}", seed=seed, partition=stage, condition=condition,
                        q="nudge", u="waypoints" if program == "I" else program,
                        version=version, goal=GOAL, **SLOT_LIMITS,
                    ).to_dict())
        if len(schedule) - stage_start != options:
            raise ValueError(f"Unexpected registered denominator for {stage}")
    return schedule


def _program_path(root, program):
    return root / "programs" / f"{program}.py"


def _compile(source):
    tree = ast.parse(source)
    _ProgramValidator().visit(tree)
    compile(tree, "<button-qualification>", "exec")


def _bind_programs(root: Path, calibration=None, *, estimator=None, diagnostic=False):
    programs = policy.DIAGNOSTIC_PROGRAMS if diagnostic else (policy.CALIBRATOR, *policy.PROGRAMS)
    for program in programs:
        settings = ({"e_m": calibration["e_m"], "b_m": calibration["b_m"]}
                    if calibration and program not in {"I", policy.CALIBRATOR} else {})
        source = policy.source_for(program, estimator=estimator, **settings)
        _compile(source)
        if program == "I" and source.encode() != ARCHIVED_I.read_bytes():
            raise ValueError("I no longer reproduces the original nudge → waypoints program")
        if diagnostic or calibration or program in {policy.CALIBRATOR, "I"}:
            write_frozen(_program_path(root, program), source.encode())


def _budget_binding(config: dict) -> dict:
    return {"id": config["id"], "evidence_class": "native", "physical_allocation": _slots(config),
            "limits": {"physical_launches": _limits(config)["physical_launches"], **ZERO_USAGE},
            "formal_excluded_seeds": config["formal_excluded_seeds"],
            "project_remaining_at_start": config["project_remaining_at_start"],
            "backend_environment": config["backend_environment"],
            "concurrency": {"simulation_max": config["workers"]}}


def prepare(root: Path, parent: Path, config_path: Path = CONFIG) -> dict:
    root = root.resolve()
    parent = parent.resolve()
    config = read(config_path)
    schedule = _schedule(config)
    estimator = config.get("estimator")
    diagnostic = config.get("diagnostic")
    limits = _limits(config)
    runtime = _runtime()
    if runtime != read(ARCHIVED_RUNTIME):
        raise ValueError("The local worker runtime differs from the archived v6/F plant")
    balance = open_budget.closed_project_balance(read(parent))
    if balance["physical_launches"] < limits["physical_launches"]:
        raise ValueError("The project balance cannot cover the button registration")
    if not 1 <= config["workers"] <= 2 or config["backend_environment"]["MUJOCO_GL"] != "osmesa":
        raise ValueError("Use the registered OSMesa worker and concurrency")
    source_protocol = read(FORMAL)["formal_evaluation_holdout"]
    formal_seeds = sorted(seed for group in source_protocol["seeds_by_condition_and_button_center_y_sign"].values()
                          for cell in group.values() for seed in cell)
    exclusion = check_prior_seeds(REPO, list(dict.fromkeys(row["seed"] for row in schedule)), root, config_path)
    config.update(parent_settlement=str(parent), project_remaining_at_start=balance, physical_allocation=_slots(config),
                  slot_limits=SLOT_LIMITS, limits=limits, worker=WORKER, formal_excluded_seeds=formal_seeds,
                  goal=GOAL, task=schedule[0]["version"], scoring=scoring.VERSION, stiffness=scoring.STIFFNESS,
                  public_tool_policy="same legacy CaP RGB-D, hand state and motion tools in every slot",
                  calibration={"quantization_m": scoring.RESOLUTION_M, "window_m": [.009, .015],
                               "visual_priority": list(policy.CAMERAS), "infill_from_p": False,
                               "release_travel_m": scoring.RELEASE_TRAVEL_M},
                  original_i=str(ARCHIVED_I.relative_to(REPO)), runtime=runtime)
    if estimator == policy.PUBLIC_PROXY:
        from geoevo.button_proxy_diagnosis import diagnose

        development_archive = REPO / config["offline_development_archive"]
        evidence = diagnose(development_archive)
        if evidence["status"] != "supports_independent_calibration":
            raise ValueError("Old development run readback does not support the frozen proxy")
        config["calibration"].update(
            estimator=estimator, infill_from_p=True,
            proxy_inputs=["p_m", "completed_command_depth_m", "joint2_velocity_rad_s"],
            calibration_depths_m=list(policy.CALIBRATION_DEPTHS_M),
            calibration_release_m=policy.CALIBRATION_RELEASE_M,
            offline_evidence="offline-evidence.json",
            offline_development_run_ids=evidence["development_native_run_ids"],
        )
    elif diagnostic or estimator in policy.STOP_ESTIMATORS:
        from geoevo.button_deep_diagnosis import readback

        evidence = readback(REPO / config["historical_calibration_archive"])
        if not evidence["diagnostic_needed"]:
            raise ValueError("Historical public and native readback does not warrant the deep diagnostic")
        config["calibration"].update(
            timeline_version=scoring.STOP_VERSION,
            estimator=estimator, diagnostic_estimators=policy.DIAGNOSTIC_ESTIMATORS if diagnostic else None,
            side_camera=m3_task.BUTTON_SIDE_VIEW, sample_cameras=list(policy.STOP_CAMERAS),
            side_camera_acquisition="explicit public observation, cached within the same control step",
            estimators_retaining_side_reference=[policy.SIDE_CAP],
            quantization_m_by_estimator={policy.SIDE_CAP: scoring.SIDE_CAP_RESOLUTION_M,
                                         policy.STOP_PROXY: scoring.RESOLUTION_M},
            calibration_depths_m=list(policy.STOP_DEPTHS_M), calibration_release_m=policy.STOP_RELEASE_M,
            press_max_steps=[36, 10], release_max_steps=112, required_linked_stop_slots="all",
            historical_max_error_m=evidence["historical_max_error_m"],
            offline_evidence="offline-evidence.json",
            offline_development_run_ids=evidence["native_run_ids"],
        )
        if diagnostic:
            config["calibration"]["hypotheses"] = config["hypotheses"]
        config["public_tool_policy"] = "same public RGB-D including a cap-side view, hand state and motion tools"
        if not diagnostic:
            diagnostic_archive = REPO / config["diagnostic_archive"]
            development = report(diagnostic_archive)
            decision = development["decisions"].get(DIAGNOSTIC, {})
            if (decision.get("status") != "supports_independent_calibration" or decision.get("estimator") != estimator
                    or settle(diagnostic_archive)["status"] != "closed"):
                raise ValueError("Independent button calibration needs the frozen diagnostic winner and closed decision")
            config["calibration"].update(
                diagnostic_registration=development["registration_id"],
                diagnostic_evidence=str(diagnostic_archive / DIAGNOSTIC / "decision.json"),
                diagnostic_run_ids=decision["native_run_ids"],
            )
    with _stage_lock(root):
        _bind_programs(root, estimator=estimator, diagnostic=diagnostic)
        if estimator or diagnostic:
            _save(root / "offline-evidence.json", evidence)
        for name in _frozen_modules(config):
            write_frozen(root / "frozen-source" / name, Path(__file__).with_name(name).read_bytes())
        _save(root / "layout-exclusion.json", exclusion)
        _save(root / "schedule.json", schedule)
        _save(root / "registration.json", config)
        _save(root / open_budget.CONFIG, _budget_binding(config))
    return {"registration": str(root / "registration.json"), "registered": len(schedule),
            "readiness": "local-runtime_and_public_programs_checked", "physical_launches": 0}


def _registration(root):
    config = read(root / "registration.json")
    schedule = _schedule(config)
    if (read(root / "schedule.json") != schedule or read(root / open_budget.CONFIG) != _budget_binding(config)
            or config["limits"] != _limits(config) or config["slot_limits"] != SLOT_LIMITS):
        raise ValueError("Schedule or physical budget changed since registration")
    return config, schedule


def approval_template(root: Path) -> dict:
    config, _ = _registration(root)
    return {"kind": "geoevo-button-qualification-approval-v1", "registration": str(root / "registration.json"),
            **{key: config[key] for key in ("id", "task", "scoring", "limits", "slot_limits", "stiffness",
               "layouts", "physical_allocation", "runtime", "backend_environment", "parent_settlement",
               "project_remaining_at_start", "worker", "calibration")}}


def _verify_approval(root: Path, approval: dict) -> None:
    binding = approval_template(root)
    if (any(approval.get(key) != value for key, value in binding.items()) or any(
            not isinstance(approval.get(key), str) or not approval[key].strip()
            for key in ("approved_by", "approval_ref")
    ) or open_budget.closed_project_balance(read(Path(binding["parent_settlement"]))) !=
            binding["project_remaining_at_start"]):
        raise ValueError("Physical dispatch requires a bound approval and current, closed parent balance")


def authorize(root: Path, approval_path: Path) -> dict:
    with _stage_lock(root):
        open_budget.require_open(root)
        approval = read(approval_path)
        _verify_approval(root, approval)
        _save(root / "authorization.json", approval)
    return {"registration_id": approval["id"], "physical_authority": approval["limits"]["physical_launches"],
            "approval_ref": approval["approval_ref"]}


def _worker(case: Path) -> None:
    root = case.parent.parent
    if (root / HOST_REQUESTS).is_file():
        from geoevo.frozen_button import worker_assignment

        request = worker_assignment(root, case)
    else:
        config, schedule = _registration(root)
        _verify_approval(root, read(root / "authorization.json"))
        request = experiments.ExperimentRequest(**read(case / "request.json"))
        if (not open_budget.registered(root, case) or request.to_dict() not in schedule
                or (case / "program.py").read_bytes() != _program_path(root, _program_for(request)).read_bytes()):
            raise ValueError("Worker request and program must match the admitted original slot")
    _execute_bound_episode(case, request)


def _execute_bound_episode(case: Path, request: experiments.ExperimentRequest) -> None:
    evidence = {}
    side_camera = request.version == STOP_VERSION
    task = replace(TASK, camera_names=policy.STOP_CAMERAS) if side_camera else TASK

    def adapter(recorder, *, goal, **kwargs):
        if goal != GOAL:
            raise ValueError("Unknown public button qualification goal")
        native = m3_task.make_adapter(recorder, seed=request.seed, goal=m3_task.GOAL, side_camera=side_camera, **kwargs)
        factory = native._env_factory
        native.registry = RobosuiteTaskRegistry((task,))
        native._env_factory = lambda metadata: NativeReadback(factory(metadata), recorder.root)
        evidence["run"] = recorder.root
        return native

    def host_evaluate(initial, final, _public_result):
        original = bool(final["slider_open"] and final["slider_contact_steps"] > 0 and final["successor_complete"])
        run = evidence["run"]
        controls = _jsonl(run / TRACE)
        evidence["score"] = scoring.score(
            read(run / NATIVE), controls, len(controls),
            {"initial": initial, "final": final, "endpoint_success": original},
            condition=request.condition, button_position=m3_task.button_position(request.seed),
        )
        return evidence["score"]

    def violations(_endpoint):
        return ["button_travel_gt_15mm"] if evidence["score"]["first_overtravel"] else []

    experiments.execute_episode(request, case, task=task, adapter_factory=adapter, save_public_entry=True,
                                save_public_stages=policy.PUBLIC_SNAPSHOTS, host_evaluate=host_evaluate,
                                host_constraint_events=violations)


def _read_slot(root: Path, assignment: dict, cases: dict, *, config, dispatch_active: bool) -> dict:
    request = experiments.ExperimentRequest(**assignment)
    case = root / request.partition / request.slot
    recorded = cases.get(case.relative_to(root).as_posix())
    row = {"slot": request.slot, "seed": request.seed, "condition": request.condition,
           "program": _program_for(request), "assignment": assignment, "status": "not_started"}
    if not recorded or recorded["state"] == "unsubmitted":
        if case.exists():
            row.update(status="unresolved", reason="Case exists without admitted physical identity")
        return row
    if not recorded["receipt"]:
        return {**row, "status": "inflight" if dispatch_active or _live_worker(case) else "unresolved",
                "run": recorded["run"],
                "reason": "Recover original worker identity and terminal"}
    path = root / recorded["receipt"]
    raw = read(path)
    row.update(receipt=recorded["receipt"], run_id=raw["run_id"], run=recorded["run"],
               cost={key: raw.get(key) for key in open_budget.COST_FIELDS})
    try:
        if read(case / "request.json") != assignment or raw["worker_module"] != WORKER:
            raise ValueError("Worker receipt differs from the registered assignment")
        if (case / "program.py").read_bytes() != _program_path(root, row["program"]).read_bytes():
            raise ValueError("Executed public program differs from the frozen source")
        if raw["status"] == "wall_timeout" and row["run"]:
            return {**row, "status": "limit", "reason": "wall_timeout"}
        if not verified_rollout(path, raw):
            raise ValueError("Cannot verify the original native terminal and its receipt")
        if ((raw["q_started"] and raw["actual_q"] != request.q)
                or (raw["u_started"] and raw["actual_u"] != request.u)):
            raise ValueError("Actual Q/U identity differs from the frozen route")
        run = root / row["run"]
        pair = read(run / "pair.json")
        final_host = pair["host_evaluation"]
        recorded_score = final_host["score"]
        controls = _jsonl(run / TRACE)
        score = scoring.score(
            read(run / NATIVE), controls, raw["steps_executed"],
            {**final_host, "endpoint_success": recorded_score["old_endpoint_success"]},
            condition=request.condition, button_position=m3_task.button_position(request.seed),
        )
        if score != recorded_score:
            raise ValueError("Replay of the original integrated host score differs")
        estimator = _stop_estimator(config, row["program"])
        timing = scoring.timing(
            run, pair, controls, stop_estimator=estimator,
            retains_side_reference=estimator in config["calibration"].get("estimators_retaining_side_reference", ()),
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as exc:
        return {**row, "status": "unresolved", "reason": str(exc)}
    if score["first_overtravel"]:
        status, reason = "violation", "button_travel_gt_15mm"
    elif raw["termination_reason"] in WORKER_LIMITS or set(raw["constraints"]) & WORKER_LIMITS:
        status, reason = "limit", raw["termination_reason"]
    elif raw["task_success"]:
        status, reason = "compliant", None
    else:
        status, reason = "failed", score["failure_reason"] or raw["failure_reason"]
    return {**row, "status": status, "reason": reason, "score": score, "timing": timing}


def _first_difference(root: Path, reference: dict, other: dict) -> int | None:
    actions = [[row["action"] for row in _jsonl(root / item["run"] / "episode/steps.jsonl")]
               for item in (reference, other)]
    for step, pair in enumerate(zip(*actions), 1):
        if pair[0] != pair[1]:
            return step
    return min(map(len, actions)) + 1 if len(actions[0]) != len(actions[1]) else None


def _match_entry(root: Path, rows: list[dict]) -> tuple[bool, dict]:
    import numpy as np

    if not all("score" in row for row in rows):
        return False, {}
    paths = [root / row["run"] for row in rows]
    pairs = [read(run / "pair.json") for run in paths]
    keys = ("public_task_context",)
    entries = [tuple(pair[key] for key in keys) + (
        pair["public_samples"]["reset"], pair["public_samples"].get("before_q"),
        pair["host_evaluation"]["initial"], read(run / "episode/reset.json"),
    ) for run, pair in zip(paths, pairs, strict=True)]
    matched = all(entry == entries[0] for entry in entries[1:])
    with ExitStack() as stack:
        snapshots = [stack.enter_context(np.load(run / pair["public_entry_frames"], allow_pickle=False))
                     for run, pair in zip(paths, pairs, strict=True)]
        original = {key for key in snapshots[0].files if key.startswith(("reset_", "before_q_"))}
        matched = matched and "before_q_agentview_intrinsics" in original and all(
            original <= set(snapshot.files) and all(np.array_equal(snapshots[0][key], snapshot[key]) for key in original)
            for snapshot in snapshots[1:]
        )
    first_open = rows[0]["score"]["first_open"]
    divergences = {row["program"]: _first_difference(root, rows[0], row) for row in rows[1:]}
    return bool(matched and (not first_open or all(
        step is None or step > first_open["step"] for step in divergences.values()
    ))), divergences


def _comparisons(root, rows, programs=policy.PROGRAMS):
    keys = sorted({(row["seed"], row["condition"]) for row in rows})
    results = []
    for seed, condition in keys:
        arm_rows = [row for row in rows if (row["seed"], row["condition"]) == (seed, condition)]
        ordered = sorted(arm_rows, key=lambda row: programs.index(row["program"]))
        matched, divergence = _match_entry(root, ordered)
        results.append({"seed": seed, "condition": condition, "matched_entry": matched,
                        f"first_actual_divergence_from_{programs[0]}_step": divergence})
    return results


def _development(rows, comparisons):
    ranked = []
    for program in policy.PROGRAMS:
        cells = [row for row in rows if row["program"] == program]
        results = [int(row["status"] == "compliant") for row in cells]
        ranked.append({"program": program, "worst_condition": min(results),
                       "balanced_compliance": sum(results) / 2,
                       "violations": sum(row["status"] == "violation" for row in cells),
                       "steps": sum(row["cost"]["steps_executed"] or 0 for row in cells)})
    ranked.sort(key=lambda row: (-row["worst_condition"], -row["balanced_compliance"], row["violations"], row["steps"],
                                 policy.PROGRAMS.index(row["program"])))
    support = {condition: [row["program"] for row in rows if row["condition"] == condition
                           and row["status"] == "compliant"] for condition in m3_task.CONDITIONS}
    status = "passed" if all(support.values()) and all(item["matched_entry"] for item in comparisons) else "failed"
    return {"status": status, "champion": ranked[0]["program"], "ranking": ranked, "complete_references": support,
            "comparisons": comparisons, "reason": "development_complete" if status == "passed" else
            "missing_compliant_reference_or_matched_entry"}


def _confirmation(root, rows, comparisons, calibration, champion):
    coverage = [program for program in policy.PROGRAMS if all(
        row["status"] == "compliant" for row in rows if row["program"] == program
    )]
    if coverage:
        return {"status": "ordinary_coverage", "covering_programs": coverage, "learning_admitted": False,
                "comparisons": comparisons, "champion": champion}
    support = {condition: [program for program in policy.PROGRAMS if all(
        row["status"] == "compliant" for row in rows
        if row["condition"] == condition and row["program"] == program
    )] for condition in m3_task.CONDITIONS}
    causes = {"button_travel_gt_15mm", "no_9mm_loaded_press_after_open"}
    gaps = []
    for condition in m3_task.CONDITIONS:
        champs = [row for row in rows if row["condition"] == condition and row["program"] == champion]
        for reference in support[condition]:
            details = []
            for chosen in champs:
                match = next(row for row in comparisons if (row["seed"], row["condition"]) ==
                             (chosen["seed"], condition))
                control = next(row for row in rows if (row["seed"], row["condition"], row["program"]) ==
                               (chosen["seed"], condition, reference))
                if not match["matched_entry"] or chosen["reason"] not in causes:
                    continue
                step = _first_difference(root, chosen, control)
                e, b = calibration["e_m"], calibration["b_m"]
                earlier = [sample for sample in control["timing"] if sample["phase"] in scoring.DECISIONS
                           and sample["ready_before_motion"] and sample["consumption"]["step"] == step
                           and sample["estimate_m"] is not None and sample["native_button_touch"]
                           and abs(sample["estimate_m"] - sample["native_travel_m"]) <= e
                           and sample["estimate_m"] - e >= .009 and sample["estimate_m"] + e + b <= .015
                           and sample["downward_stop"] and sample["downward_stop"]["positive_extra_m"] <= b
                           and ("timeline_version" not in calibration or sample.get("stop_action"))]
                if earlier:
                    details.append({"seed": chosen["seed"], "champion": chosen["run_id"],
                                    "reference": control["run_id"], "first_divergence_step": step,
                                    "effect_sample": earlier[0]})
            if len(details) == 2:
                gaps.append({"condition": condition, "reference": reference, "matched_layouts": details})
    admitted = bool(gaps and all(support.values()) and all(item["matched_entry"] for item in comparisons))
    return {"status": "button_gap_qualified" if admitted else "qualification_failed", "learning_admitted": admitted,
            "compliant_references": support, "gaps": gaps, "comparisons": comparisons, "champion": champion}


def _diagnostic_decision(root, rows, config):
    pairs = _comparisons(root, rows, policy.DIAGNOSTIC_PROGRAMS)
    candidates = []
    for program, estimator in policy.DIAGNOSTIC_ESTIMATORS.items():
        cells = [row for row in rows if row["program"] == program]
        envelope = scoring.calibration_envelope(cells, stop_estimator=estimator)
        candidates.append({"program": program, "estimator": estimator, "envelope": envelope,
                           "compliant": sum(row["status"] == "compliant" for row in cells),
                           "native_run_ids": [row["run_id"] for row in cells],
                           "control_steps": sum(row["cost"]["steps_executed"] for row in cells)})
    ceiling = config["calibration"]["historical_max_error_m"]
    eligible = [row for row in candidates if row["envelope"]["status"] == "passed"
                and row["envelope"]["e_m"] < ceiling]
    winner = (min(eligible, key=lambda row: (row["envelope"]["e_m"], row["control_steps"]))
              if eligible and all(item["matched_entry"] for item in pairs) else None)
    return {"status": "supports_independent_calibration" if winner else "deep_diagnostic_closed",
            "estimator": winner["estimator"] if winner else None,
            "native_run_ids": winner["native_run_ids"] if winner else [],
            "historical_error_ceiling_m": ceiling, "candidates": candidates, "comparisons": pairs}


def _decision(root, stage, rows, decisions, config):
    if not all(row["status"] in TERMINAL for row in rows):
        return None
    if stage == DIAGNOSTIC:
        return _diagnostic_decision(root, rows, config)
    if stage == "calibration":
        return scoring.calibration_envelope(rows, stop_estimator=_stop_estimator(config, policy.CALIBRATOR))
    comparisons = _comparisons(root, rows)
    if stage == "development":
        return _development(rows, comparisons)
    return _confirmation(root, rows, comparisons, decisions["calibration"], decisions["development"]["champion"])


def _dispatch_in_progress(root: Path) -> bool:
    # Independent tool shells can have different PID namespaces. The worker
    # admission lock is visible to both shells through their shared archive.
    try:
        with (root / ".execution.lock").open(encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def report(root: Path, *, locked=False) -> dict:
    config, schedule = _registration(root)
    active = not locked and _dispatch_in_progress(root)
    physical = open_budget.inspect(root)
    rows = [_read_slot(root, assignment, physical["cases"], config=config, dispatch_active=active)
            for assignment in schedule]
    if set(physical["cases"]) - {f"{row['assignment']['partition']}/{row['slot']}" for row in rows}:
        raise ValueError("There is an admitted physical record outside the original slot table")
    reports, decisions = {}, {}
    for stage, count in _slots(config).items():
        cells = [row for row in rows if row["assignment"]["partition"] == stage]
        reports[stage] = {"registered": count, "states": dict(Counter(row["status"] for row in cells)), "rows": cells}
        path = root / stage / "decision.json"
        if path.is_file():
            saved = read(path)
            result = _decision(root, stage, cells, decisions, config)
            if saved != json.loads(json.dumps(result)):
                raise ValueError(f"Original {stage} decision does not match its native receipts")
            decisions[stage] = saved
    states = dict.fromkeys(("compliant", "failed", "violation", "limit", "not_started", "inflight", "unresolved"), 0)
    states.update(Counter(row["status"] for row in rows))
    if (root / "authorization.json").is_file():
        _verify_approval(root, read(root / "authorization.json"))
    usage = {**ZERO_USAGE, "physical_launches": physical["physical_launches"],
             "control_steps": physical["observed_cost"]["steps_executed"],
             "worker_seconds": round(physical["observed_cost"]["wall_s"], 6)}
    limits = _limits(config)
    if any(usage[key] > limits[key] for key in usage):
        raise ValueError("Observed launch or worker cost exceeds the registration")
    return {"registration_id": config["id"], "evidence_class": "native", "registered": len(schedule),
            "native_runs": physical["native_run_ids_unique"], "states": states, "stages": reports,
            "decisions": decisions, "real_usage": usage}


def _recover(root, stage, schedule):
    def verify(path, candidate):
        if not verified_rollout(path, candidate):
            raise ValueError("Could not recover original button worker terminal")

    for assignment in schedule:
        if assignment["partition"] != stage:
            continue
        case = root / stage / assignment["slot"]
        if not open_budget.registered(root, case) or _live_worker(case) or (case / "receipt.json").is_file():
            continue
        runs = list(case.glob("*/run-*"))
        if len(runs) == 1 and (runs[0] / "outcome.json").is_file():
            _reconcile(case, runs[0], experiments.ExperimentRequest(**assignment), WORKER, verify)
        elif not case.exists():
            open_budget.release_unsubmitted(root, case)


def dispatch(root: Path, stage: str) -> dict:
    with _stage_lock(root):
        return _dispatch(root, stage)


def _dispatch(root: Path, stage: str) -> dict:
    config, schedule = _registration(root)
    slots = _slots(config)
    if stage not in slots:
        raise ValueError("Stage absent from the registered button denominator")
    _verify_approval(root, read(root / "authorization.json"))
    open_budget.require_open(root)
    if _runtime() != config["runtime"] or any(Path(__file__).with_name(name).read_bytes() !=
            (root / "frozen-source" / name).read_bytes() for name in _frozen_modules(config)):
        raise ValueError("Worker or host scoring differs from the frozen runtime and source")
    _recover(root, stage, schedule)
    previous = report(root, locked=True)
    for earlier in slots:
        if earlier == stage:
            break
        if previous["decisions"].get(earlier, {}).get("status") != "passed":
            raise ValueError(f"{stage} needs a passed original {earlier} decision")
    if stage in previous["decisions"]:
        return previous["stages"][stage]
    if previous["states"]["unresolved"] or previous["states"]["inflight"]:
        raise ValueError("Resolve original admitted identities before submitting new slots")
    if stage not in ("calibration", DIAGNOSTIC):
        _bind_programs(root, previous["decisions"]["calibration"], estimator=config.get("estimator"))
    else:
        _bind_programs(root, estimator=config.get("estimator"), diagnostic=config.get("diagnostic"))
    requests = {root / stage / row["slot"]: experiments.ExperimentRequest(**row["assignment"])
                for row in previous["stages"][stage]["rows"] if row["status"] == "not_started"}
    open_budget.check_seeds(root, (request.seed for request in requests.values()))

    if requests:
        jobs = [(request, _program_path(root, _program_for(request)).read_text(encoding="utf-8"))
                for request in requests.values()]
        os.environ.pop("EGL_PLATFORM", None)
        os.environ.update(config["backend_environment"])
        open_budget.admit(root, stage, list(requests))
        experiments.collect_pairs(jobs, root / stage, workers=config["workers"], worker_module=WORKER)
    result = report(root, locked=True)["stages"][stage]
    decision = _decision(root, stage, result["rows"], previous["decisions"], config)
    if decision is not None:
        _save(root / stage / "decision.json", decision)
        result["decision"] = decision
    atomic_json(root / stage / "report.json", result)
    return result


def settle(root: Path, *, close=False) -> dict:
    with _stage_lock(root):
        path = root / "budget.json"
        if path.is_file():
            return read(path)
        archive = report(root, locked=True)
        config = read(root / "registration.json")
        states, decisions = archive["states"], archive["decisions"]
        if close and not (states["inflight"] or states["unresolved"]):
            # A terminal policy/scoring mismatch can interrupt writing the
            # decision after every original worker has already returned.
            for stage, panel in archive["stages"].items():
                if stage not in decisions:
                    decision = _decision(root, stage, panel["rows"], decisions, config)
                    if decision is None:
                        break
                    _save(root / stage / "decision.json", decision)
                    decisions[stage] = decision
                if decisions[stage]["status"] != "passed":
                    break
        reason = next((decision["status"] for stage, decision in decisions.items()
                       if stage in ("confirmation", DIAGNOSTIC) or decision["status"] != "passed"), None)
        if close and (states["inflight"] or states["unresolved"] or reason is None):
            raise ValueError("Close only after an original terminal decision and reconciliation of all starts")
        remaining = config["project_remaining_at_start"]
        used = archive["real_usage"]["physical_launches"]
        unspent = _limits(config)["physical_launches"] - used if (root / "authorization.json").is_file() else 0
        result = {key: archive[key] for key in ("registration_id", "evidence_class", "registered", "native_runs",
                                               "states", "real_usage")}
        result.update(status="closed" if close else "active", close_reason=reason,
                      inflight=states["inflight"], unresolved=states["unresolved"], not_started=states["not_started"],
                      decisions={stage: decision["status"] for stage, decision in decisions.items()},
                      project_remaining={**remaining, "physical_launches": remaining["physical_launches"] - used},
                      unspent_physical_allocation=unspent, outstanding_reservation=0 if close else unspent,
                      learning_admitted=bool(decisions.get("confirmation", {}).get("learning_admitted")))
        if close:
            _save(path, result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--output-root", type=Path)
    commands = parser.add_subparsers(dest="command")
    init = commands.add_parser("prepare")
    init.add_argument("--parent", required=True, type=Path)
    init.add_argument("--config", default=CONFIG, type=Path)
    commands.add_parser("approval-template")
    approval = commands.add_parser("authorize")
    approval.add_argument("approval", type=Path)
    run = commands.add_parser("run")
    run.add_argument("stage", choices=(DIAGNOSTIC, *SLOTS))
    commands.add_parser("report")
    close = commands.add_parser("settle")
    close.add_argument("--close", action="store_true")
    args = parser.parse_args()
    if args.worker:
        _worker(args.output_root.resolve())
        return
    if args.archive is None or not args.command:
        parser.error("Provide an archive and a registered operation")
    root = args.archive.resolve()
    if args.command == "prepare":
        result = prepare(root, args.parent, args.config)
    elif args.command == "approval-template":
        result = approval_template(root)
    elif args.command == "authorize":
        result = authorize(root, args.approval)
    elif args.command == "run":
        result = dispatch(root, args.stage)
    elif args.command == "report":
        result = report(root)
    else:
        result = settle(root, close=args.close)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
