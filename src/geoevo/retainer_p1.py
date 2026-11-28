"""Register and execute the retainer P1 source blocks through the directional worker."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from functools import partial
from importlib import import_module
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

from geoevo import experiments, frozen_run, open_budget
from geoevo import retainer_source as source
from geoevo.alignment_learning import ARMS, PAIR_COST, PROXIES, EffectModel
from geoevo.alignment_study import _verify_recovery, freeze_json
from geoevo.comparison_evidence import endpoint
from geoevo.frozen_request import _reconcile
from geoevo.m3_supplement import read, write_frozen
from geoevo.open_compare import _live_worker
from geoevo.open_pilot import _stage_lock
from geoevo.retainer_direction_review import VERSION as DIRECTION_REVIEW_VERSION
from geoevo.retainer_direction_review import direction_requirements, source_direction_review
from geoevo.retainer_directional import (
    CONDITIONS,
    MAX_STEPS,
    TIMEOUT_S,
    WORKER_MODULE,
    public_workorder,
)
from geoevo.retainer_directional_policy import CANDIDATES, DIRECTIONS, INSPECTION, source_for
from geoevo.retainer_directional_score import score
from geoevo.retainer_directional_study import MODULES as DIRECTIONAL_MODULES
from geoevo.retainer_directional_study import REPO, _runtime
from geoevo.retainer_effects import (
    CONTEXTS,
    EFFECT_METRICS,
    FIXTURE_MARGINS,
    FIXTURE_RESOLUTION,
    GOAL_MINIMUMS,
    _design,
    _support_forecast,
    compile_frozen,
    directional_frozen_decision,
)
from geoevo.retainer_qualification_report import (
    _match_actions,
    _violation,
    disposition,
    paired_panel,
)
from geoevo.task_intake import workorder_request

KIND = "geoevo-retainer-p1-v1"
FIXTURE_WORKER = "geoevo.retainer_p1"
PLAN = Path("configs/geoevo/retainer-p1-plan.json")
BATCH4_PLAN = Path("configs/geoevo/retainer-p1-batch4-plan.json")
FIXTURE_PLAN = Path("configs/geoevo/retainer-p1-fixture.json")
MODULES = (*DIRECTIONAL_MODULES, "geoevo.retainer_p1", "geoevo.retainer_source", "geoevo.retainer_effects",
           "geoevo.retainer_qualification_report", "geoevo.alignment_learning", "geoevo.open_budget")
PHASES = ("initialize", "learning", "selection", "confirmation", "target", "replacement")
ROLES = (*ARMS, "C")
BASE_RESOURCE_LIMITS = {"experiment_actor_entries": 0, "probes": 0, "facility_recovery": 0,
                        "real_robot_runs": 0, "new_paid_services": 0}
CONVERGENCE_POLICY = {
    "pre_dispatch": "insufficient_discrimination_leaves_plan_unregistered",
    "sampling": "keep_registered_tie_order_and_report_observed_convergence",
    "before_target": "stop_block_if_any_DEC_control_first_choice_converges_in_all_contexts",
    "replacement": "keep_unspent_slots_when_no_actual_same_context_DEC_ENT_action_difference",
}
QUALIFICATION_CONTRACT = (
    WORKER_MODULE, "geoevo.retainer_directional_policy", "geoevo.retainer_directional_score",
    "geoevo.retainer_policy", "geoevo.retainer_task", "geoevo.m3_task_policy",
    "geoevo.robosuite_bridge", "geoevo.task_intake", "geoevo.workorder",
    "geoevo.workorder_events", "geoevo.experiments",
)


def _modules(plan):
    return (*MODULES, "geoevo.retainer_direction_review") if "direction_review" in plan else MODULES


def _allocation(plan, *, fixture):
    optional = {"sampling_high_minimums_m", "direction_review", "convergence_policy"}
    if (not {"id", "blocks"} <= plan.keys() <= {"id", "blocks"} | optional
            or len(plan["blocks"]) != (2 if fixture else 3)):
        raise ValueError("Use two fixture blocks or three registered native source blocks")
    if "direction_review" in plan and (
        fixture or plan["direction_review"] != {"version": DIRECTION_REVIEW_VERSION,
                                                "requirements": direction_requirements()}
    ):
        raise ValueError("The native P1 plan must bind both published directional corridor requirements")
    if (("convergence_policy" in plan or "direction_review" in plan)
            and plan.get("convergence_policy") != CONVERGENCE_POLICY):
        raise ValueError("The P1 plan must bind the registered ranking and action-convergence policy")
    allocations, seeds = {}, set()

    def check(row):
        seed, condition = row
        if type(seed) is not int or seed < 1 or seed in seeds or condition not in CONDITIONS:
            raise ValueError("Each prospective layout must be independent and use a known condition")
        seeds.add(seed)

    for block, spec in plan["blocks"].items():
        if (not block.isalnum() or set(spec) != set(PHASES) - {"replacement"}
                or set(spec["learning"]) != set(ARMS) or len(spec["target"]) != 4):
            raise ValueError(f"Incomplete source or target panels in block {block}")
        rounds = {len(rows) for rows in spec["learning"].values()}
        if len(rounds) != 1 or not 1 <= next(iter(rounds)) <= 4 or (not fixture and rounds != {4}):
            raise ValueError("All arms in a block must have the same registered number of rounds")
        for panel in (spec["initialize"], spec["selection"], spec["confirmation"],
                      *(panel for arm in ARMS for panel in spec["learning"][arm])):
            if set(panel) != set(CONTEXTS):
                raise ValueError("Register one layout per public context in each panel")
            for row in panel.values():
                check(row)
        for row in spec["target"]:
            check(row)
        for phase in ("initialize", "selection", "confirmation"):
            allocations[f"{block}:{phase}"] = len(CONTEXTS) * len(CANDIDATES)
        for arm in ARMS:
            allocations[f"{block}:learning:{arm}"] = len(spec["learning"][arm]) * len(CANDIDATES)
        allocations[f"{block}:target"] = len(spec["target"]) * len(DIRECTIONS) * len(ROLES)
        allocations[f"{block}:replacement"] = 2
    return allocations, seeds


def _limits(slots):
    return {"physical_launches": slots, "control_steps": slots * MAX_STEPS, "worker_seconds": slots * TIMEOUT_S,
            **BASE_RESOURCE_LIMITS}


def _qualification(admission):
    decision = read(admission)
    host = read(admission.with_name("admission-host.json"))
    from geoevo.retainer_qualification import read_frozen

    archive = Path(host["qualification_archive"]).resolve()
    original = read(archive / "registration.json")
    close = read(archive / "budget.json")
    if decision.get("p1_admitted") is not True:
        raise ValueError("P1 requires a passing independent native qualification")
    balance = open_budget.closed_project_balance(close)
    actual = read_frozen(archive, ["report"])
    statuses = {stage: outcome["status"] for stage, outcome in actual["decisions"].items()}
    if (decision.get("schema") != source.SCHEMA or decision.get("p1_admitted") is not True
            or decision["evidence_class"] != "native" or decision["qualification_id"] != original["id"]
            or host["qualification_id"] != original["id"] or close["registration_id"] != original["id"]
            or actual["registration_status"] != "authorized" or close["status"] != "closed"
            or not original["independent_registration"] or close.get("inflight")
            or close["unresolved"] or close["outstanding_reservation"] or statuses != close["decisions"]
            or set(statuses) != {"source-development", "source-qualification", "target-qualification"}
            or set(statuses.values()) != {"passed"}
            or close["registered"] != 40 or actual["not_started"] or actual["unresolved"]
            or actual["real_usage"] != close["real_usage"]
            or host["project_remaining"] != balance
            or set(host["excluded_layouts"]) != set(original["formal_excluded_seeds"]) |
            {seed for seeds in original["layouts"].values() for seed in seeds}
            or decision["margins_m"] != actual["decisions"]["source-development"]["readout_error"]
            or decision["resolution_m"] != original["stage_criteria"]["effect_resolution"]
            or decision["definitions"] != source.qualification_definitions(original)
            or not original.get("c_profile")
            or original["slot_limits"] != {"max_steps": MAX_STEPS, "timeout_s": TIMEOUT_S}
            or read(archive / "runtime.json") != _runtime()):
        raise ValueError("P1 requires a closed, passing native qualification and matching public admission")
    for name in QUALIFICATION_CONTRACT:
        if (archive / "frozen-source" / f"{name}.py").read_bytes() != Path(import_module(name).__file__).read_bytes():
            raise ValueError(f"P1 runtime module differs from the qualified source: {name}")
    for role in (*CANDIDATES, "C"):
        enrolled = archive / "programs" / f"{role}.py"
        if enrolled.read_text(encoding="utf-8") != source_for(role, **source.control_options(decision["definitions"])):
            raise ValueError(f"P1 controller differs from the qualified program: {role}")
    bundles = []
    for stage in ("source-development", "source-qualification"):
        original_source = source.project_pairs(actual["stages"][stage]["rows"], margins=decision["margins_m"],
                                               resolution=decision["resolution_m"])
        bound_source = {**original_source, **source._public_bundle(original_source)}
        if profiles := source.control_options(decision["definitions"]):
            bound_source["control_profiles"] = profiles
        if source.read_bundle(admission.parent / stage) != bound_source:
            raise ValueError(f"Public admission does not reproduce licensed source runs: {stage}")
        bundles.append(original_source)
    return decision, {
        **host, "backend_environment": original["backend_environment"], "workers": original.get("workers", 1),
        **({"direction_review": {"version": review["version"], "requirements": review["requirements"],
                                  "independent_source": source_direction_review(actual["stages"]["source-qualification"])}}
           if (review := original.get("physical_review", {}).get("direction_review")) else {}),
    }, bundles


def _direction_value(counts, candidate):
    expected = []
    for goal in DIRECTIONS:
        totals = [2 + sum(counts[candidate.context, action, goal, value] for value in (False, True))
                  for action in candidate.actions]
        left, right = [(1 + counts[candidate.context, action, goal, True]) / total
                       for action, total in zip(candidate.actions, totals, strict=True)]
        left_count, right_count = totals
        after = sum((left if a else 1 - left) * (right if b else 1 - right) *
                    max((left_count * left + a) / (left_count + 1), (right_count * right + b) / (right_count + 1))
                    for a, b in product((0, 1), repeat=2))
        expected.append(max(0., after - max(left, right)))
    return sum(expected) / (2 * PAIR_COST)


def _rank_pairs(model, arm, offers, directions=None):
    ranks = model.rank_pairs(arm, offers)
    if arm != "DEC" or directions is None:
        return ranks
    counts = Counter(directions)
    weighted = [replace(item, score=(len(PROXIES) * item.score + _direction_value(counts, item)) /
                        (len(PROXIES) + len(DIRECTIONS))) for item in ranks]
    return sorted(weighted, key=lambda item: (-round(item.score, 13), sum(item.action_visits),
                                              item.context_visits, max(item.action_visits)))


def _sampling_check(plan, bundles, margins):
    """Compare sampling choices on the same earlier, licensed source history."""
    contrasts = {arm: [] for arm in ARMS if arm != "DEC"}
    offers = {context: tuple(CANDIDATES) for context in CONTEXTS}
    conditions = {context: {block["initialize"][context][1] for block in plan["blocks"].values()}
                  for context in CONTEXTS}
    evidence = {}
    use_directions = "direction_review" in plan
    direction_sources = {"pairs": [pair for bundle in bundles for pair in bundle["pairs"]]}
    design = _design(margins, high_minimums=plan.get("sampling_high_minimums_m"))
    for bundle in bundles:
        bindings = {record["run_id"]: record.get("condition") for record in bundle["host_validation"]}
        for pair in bundle["pairs"]:
            if (pair["matched"] and pair["first_different_command_step"] is not None
                    and all(row["status"] == "observed" and row["source_compliant"] for row in pair["effects"])):
                first, second = pair["effects"]
                context = first["context"]
                if (context in CONTEXTS and second["context"] == context
                        and bindings[first["provenance"]["run_id"]] in conditions[context]):
                    evidence.setdefault(context, []).append(tuple(map(source._effect_row, pair["effects"])))

    if set(evidence) == set(CONTEXTS):
        # The replay starts with one pair per context and optionally adds
        # one distinct licensed layout. It never supplies support to a P1 arm.
        for beginning in product(*(evidence[context] for context in CONTEXTS)):
            if len({pair[0].layout_id for pair in beginning}) != len(CONTEXTS):
                continue
            initial = [row for pair in beginning for row in pair]
            available = [pair for pairs in evidence.values() for pair in pairs
                         if pair[0].layout_id not in {row.layout_id for row in initial}]
            for extra in ((), *available):
                rows = [*initial, *extra]
                model = EffectModel(design, learning=rows)
                directions = (tuple(source.direction_observations(direction_sources, run_ids={row.run_id for row in rows}))
                              if use_directions else None)
                ranks = {arm: _rank_pairs(model, arm, offers, directions)[0] for arm in ARMS}
                for arm, witnesses in contrasts.items():
                    if ranks["DEC"].context != ranks[arm].context:
                        witnesses.append({
                            "source_run_ids": [row.run_id for row in rows],
                            "DEC": asdict(ranks["DEC"]), arm: asdict(ranks[arm]),
                        })
    support_capacity = {
        block: {
            arm: {"initial_pairs_per_context": 1, "required_additional_pairs": len(CONTEXTS),
                  "registered_additional_pairs": len(rounds),
                  "reachable": len(rounds) >= len(CONTEXTS) and all(
                      any(context in panel for panel in rounds) for context in CONTEXTS
                  )}
            for arm, rounds in block_spec["learning"].items()
        }
        for block, block_spec in plan["blocks"].items()
    }
    minimums = {goal: dict(zip(EFFECT_METRICS, GOAL_MINIMUMS[goal], strict=True)) for goal in DIRECTIONS}
    return {
        "status": "passed" if all(contrasts.values()) and all(
            arm["reachable"] for block in support_capacity.values() for arm in block.values()
        ) else "insufficient_discrimination",
        "licensed_pairs": {context: len(evidence.get(context, [])) for context in CONTEXTS},
        "source_conditions": {context: sorted(values) for context, values in conditions.items()},
        "matched_history_choice_differences": contrasts, "support_capacity": support_capacity,
        "deployment_minimums_m": minimums,
        "sampling_high_minimums_m": plan.get("sampling_high_minimums_m"),
        "distinct_directional_minimums": len({GOAL_MINIMUMS[goal] for goal in DIRECTIONS}) == len(DIRECTIONS),
        **({"sampling_direction_requirements": plan["direction_review"],
            "observed_direction_trials": sum(1 for _ in source.direction_observations(direction_sources))}
           if use_directions else {}),
        "counts_toward_p1_learning": False,
    }


def _replay_development(plan, archive):
    from geoevo.retainer_qualification import DEVELOPMENT, read_frozen

    archive = archive.resolve()
    config = read(archive / "registration.json")
    if not config.get("development_only"):
        raise ValueError("Replay requires a development-only archive")
    close = read(archive / "budget.json")
    open_budget.closed_project_balance(close)
    stage = read_frozen(archive, ["report", DEVELOPMENT])
    decision = stage["decision"]
    if close["registration_id"] != config["id"] or close["decisions"] != {DEVELOPMENT: decision["status"]}:
        raise ValueError("Development decision differs from its original settlement")
    margins = decision["readout_error"]
    review = {"status": "unavailable", "reason": "Development lacks both calibrated public effect margins"}
    if all(margins.get(metric) is not None for metric in EFFECT_METRICS):
        bundle = source.project_pairs(stage["rows"], margins=margins, resolution=decision["effect_resolution"])
        review = _sampling_check(plan, [bundle], margins)
        review["development_pairs_for_replay"] = review.pop("licensed_pairs")
    if "direction_review" in plan:
        review["direction_geometry"] = source_direction_review(stage)
        review["direction_effect_status"] = "needs_independent_qualification"
    return {
        "registration_id": config["id"], "archive": str(archive), "physical_authority": 0,
        "control_profile": config["control_profile"], "scoring_version": config["scoring_version"],
        "development_states": stage["states"], "development_decision": decision["status"],
        "target_results_accessed": False, "review": review,
    }


def prepare(config, root, *, fixture=False, admission=None):
    plan = read(config)
    allocations, seeds = _allocation(plan, fixture=fixture)
    limits = _limits(sum(allocations.values()))
    if fixture:
        if admission is not None:
            raise ValueError("A fixture registration uses its own synthetic evidence")
        decision = {"margins_m": FIXTURE_MARGINS, "resolution_m": FIXTURE_RESOLUTION, "definitions": {}}
        host = {"project_remaining": {"physical_launches": 0}, "excluded_layouts": []}
    else:
        if admission is None:
            raise ValueError("Prepare native P1 with the independent physical qualification admission")
        decision, host, bundles = _qualification(admission)
        if seeds.intersection(host["excluded_layouts"]) or limits["physical_launches"] > host["project_remaining"]["physical_launches"]:
            raise ValueError("P1 layouts or resource bounds conflict with the closed qualification")
        preflight = _sampling_check(plan, bundles, decision["margins_m"])
        if order := plan.get("direction_review"):
            geometry = host.get("direction_review") or {}
            actual = geometry.get("independent_source", {})
            crossover = Counter(
                (cell["condition"], *(tuple(cell["combined_choices"][goal]) for goal in DIRECTIONS))
                for cell in actual.get("cells", ()) if cell["state"] == "opposite_nominal_choices"
            )
            replicated = max(crossover.values(), default=0)
            same_order = all(geometry.get(key) == value for key, value in order.items())
            direction_passed = same_order and replicated >= 2 and preflight["observed_direction_trials"] > 0
            preflight["direction_effect_review"] = {
                "status": "passed" if direction_passed else "distinct_direction_effect_not_established",
                "same_registered_order": same_order, "replicated_independent_source_crossover": replicated,
                "source_public_geometry": actual,
            }
            if not direction_passed:
                preflight["status"] = "insufficient_discrimination"
        # A failed review must permit a revised prospective plan in a new archive.
        if preflight["status"] != "passed":
            return {"id": plan["id"], "evidence_class": "native", "registered": 0,
                    "proposed_slots": sum(allocations.values()), "physical_authority": 0,
                    "pre_dispatch_review": preflight}
    registration = {
        "kind": KIND, "plan": plan, "evidence_class": "synthetic" if fixture else "native",
        "worker": FIXTURE_WORKER if fixture else WORKER_MODULE, "physical_allocation": allocations,
        "limits": dict.fromkeys(limits, 0) if fixture else limits,
        "project_remaining_at_start": host["project_remaining"], "formal_excluded_seeds": host["excluded_layouts"],
        "source_admission": decision, "admission_host": host,
        "modules": list(_modules(plan)), "slot_limits": {"max_steps": MAX_STEPS, "timeout_s": TIMEOUT_S},
        **({"fixture_launches": sum(allocations.values())} if fixture else {
            "pre_dispatch_review": preflight, "backend_environment": host["backend_environment"],
            "workers": host["workers"],
        }),
    }
    with _stage_lock(root):
        freeze_json(root / "registration.json", registration)
        freeze_json(root / "runtime.json", _runtime())
        for module in _modules(plan):
            path = Path(import_module(module).__file__)
            write_frozen(root / "frozen-source" / f"{module}.py", path.read_bytes())
        if fixture:
            _bind_budget(root, registration)
    return {"id": plan["id"], "evidence_class": registration["evidence_class"], "registered": sum(allocations.values()),
            "physical_limits": registration["limits"], "physical_authority": 0,
            **({"pre_dispatch_review": preflight} if not fixture else {})}


def _load(root):
    config = read(root / "registration.json")
    if (config["kind"] != KIND or config["modules"] != list(_modules(config["plan"]))
            or read(root / "runtime.json") != _runtime()):
        raise ValueError("Use P1's registered runtime and original source")
    fixture = config["evidence_class"] == "synthetic"
    allocation, seeds = _allocation(config["plan"], fixture=fixture)
    limits = _limits(sum(allocation.values()))
    if config["physical_allocation"] != allocation or config["limits"] != (
        dict.fromkeys(limits, 0) if fixture else limits
    ) or seeds.intersection(config["formal_excluded_seeds"]):
        raise ValueError("P1 dispatch parameters differ from the registered slot panel")
    return config


def _approval(root, config):
    return {"kind": "geoevo-retainer-p1-approval-v1", "id": config["plan"]["id"], "plan": config["plan"],
            "source_qualification": config["source_admission"]["qualification_id"],
            "source_definitions": config["source_admission"]["definitions"],
            "qualification_archive": config["admission_host"]["qualification_archive"],
            "pre_dispatch_review": config["pre_dispatch_review"],
            "project_remaining_at_start": config["project_remaining_at_start"],
            "backend_environment": config["backend_environment"],
            "workers": config["workers"],
            "limits": config["limits"], "slot_limits": config["slot_limits"], "runtime": read(root / "runtime.json")}


def _matches_approval(root, config, approval):
    return (
        config["evidence_class"] == "native" and config["source_admission"]["p1_admitted"] is True
        and config["pre_dispatch_review"]["status"] == "passed"
        and all(approval.get(key) == value for key, value in _approval(root, config).items())
        and all(isinstance(approval.get(key), str) and approval[key].strip()
                for key in ("approval_ref", "approved_by"))
    )


def _bind_budget(root, config):
    keys = ("evidence_class", "physical_allocation", "limits", "project_remaining_at_start", "formal_excluded_seeds")
    freeze_json(root / open_budget.CONFIG, {key: config[key] for key in (*keys, "fixture_launches") if key in config})


def authorize(root, file):
    with _stage_lock(root):
        config, approval = _load(root), read(file)
        open_budget.require_open(root)
        if not _matches_approval(root, config, approval):
            raise ValueError("Native P1 requires separate approval bound to this registration")
        freeze_json(root / "authorization.json", approval)
        _bind_budget(root, config)
        return {"registration_id": config["plan"]["id"], "approval_ref": approval["approval_ref"],
                "authority": config["limits"]}


def _directory(root, block, phase, arm=None, number=None):
    path = root / "blocks" / block / phase
    if arm is not None:
        path /= arm
    return path / f"round-{number}" if number is not None else path


def _request(block, phase, arm, layout, goal, action, label, *, source_context=None, side_view=False):
    seed, condition = layout
    return workorder_request(
        WORKER_MODULE, public_workorder(goal), slot=f"{block}-{phase}-{label}-{goal}-{arm}-{action}",
        seed=seed, condition=condition, partition=f"p1-{phase}", q="closed_entry", u=action,
        sampling={"block": block, "arm": arm, "source_context": source_context,
                  **({"retainer_side_view": True} if side_view else {})},
    )


def _source_jobs(config, block, phase, panel, *, arm="shared", label=None):
    definitions = config["source_admission"]["definitions"]
    kwargs = source.control_options(definitions)
    return [(_request(block, phase, arm, layout, INSPECTION, action, f"{label or phase}-{context}",
                      source_context=context, side_view=definitions.get("retainer_side_view")), source_for(action, **kwargs))
            for (context, layout), action in product(panel.items(), CANDIDATES)]


def _receipt(root, directory, config, assignment, program, dispatch):
    slot = assignment["slot"]
    case = directory / slot
    receipt = case / "receipt.json"
    record = {"assignment": assignment, "block": assignment["sampling"]["block"],
              "arm": assignment["sampling"]["arm"], "source_phase": assignment["partition"].removeprefix("p1-"),
              "state": "not_started", "evidence_class": config["evidence_class"], "verified": False}
    admitted = dispatch.get(case.relative_to(root).as_posix(), {}).get("state") == "admitted"
    if not admitted and not case.exists():
        return record
    originals = list(case.glob(f"{assignment['seed']:04d}/run-*"))
    if len(originals) > 1:
        raise ValueError(f"More than one original run registered for {slot}")
    original = originals[0] if originals else None
    native_id = None if original is None else original.name
    record.update(state="unresolved", run_id=native_id, receipt=str(receipt))
    if original is not None:
        costs = open_budget.partial_cost(original)
        record.update(steps=costs.get("steps_executed"), simulator_s=costs.get("simulator_duration_s"),
                      tool_calls=costs.get("tool_calls"), wall_s=(costs.get("timing") or {}).get("wall_s"))
    if admitted and receipt.is_file():
        try:
            outer = read(receipt)
            if outer["worker_module"] != config["worker"] or outer["run_id"] != native_id:
                raise ValueError(f"Receipt differs from the registered worker or native identity: {slot}")
            record.update(endpoint(receipt, assignment=assignment, program=program, score=score,
                                   evidence_class=config["evidence_class"]))
            if record["verified"]:
                if Path(record["program"]).read_bytes() != program.read_bytes():
                    raise ValueError("Native program differs from the registered controller")
                public_result = read(Path(record["native_program_result"])).get("result") or {}
                diagnostics = public_result.get("policy_diagnostics") or {}
                definitions = config["source_admission"]["definitions"]
                if (config["evidence_class"] == "native"
                        and (record["scoring_version"] != definitions["scoring_version"]
                             or record["task_version"] != definitions["task_version"]
                             or (outer["q_started"] and diagnostics.get("control_profile")
                                 != definitions.get("control_profile")))):
                    raise ValueError("Native controller, readout or scorer differs from qualification")
                record["control_profile"] = diagnostics.get("control_profile")
                record["public_opening_choice"] = {
                    "frozen_selection": diagnostics.get("frozen_selection"),
                    "opening_attempts": diagnostics.get("opening_attempts", []),
                }
        except (OSError, ValueError, KeyError, TypeError) as exc:
            record.update(state="unresolved", verified=False, evidence_error=str(exc))
    record["inflight"] = record["state"] == "unresolved" and _live_worker(case)
    return record


def _rows(root, directory, config):
    frozen = directory / "schedule.json"
    if not frozen.is_file():
        return []
    dispatch = open_budget._entries(root)
    return [_receipt(root, directory, config, assignment,
                     directory / "programs" / f"{assignment['slot']}.py", dispatch)
            for assignment in read(frozen)]


def _run_slots(root, directory, config, allocation, jobs):
    if not jobs:
        return []
    freeze_json(directory / "schedule.json", [request.to_dict() for request, _ in jobs])
    dispatch = open_budget._entries(root)
    pending = []
    for request, program in jobs:
        path = directory / "programs" / f"{request.slot}.py"
        write_frozen(path, program.encode())
        case = directory / request.slot
        entry = dispatch.get(case.relative_to(root).as_posix(), {})
        receipt = case / "receipt.json"
        if entry.get("state") == "admitted":
            if not case.exists() and open_budget._start_time(entry["pid"]) != entry["pid_start"]:
                open_budget.release_unsubmitted(root, case)
                pending.append((request, program))
            elif not _live_worker(case) and not (
                receipt.is_file() and read(receipt)["status"] in ("completed", "wall_timeout")
            ):
                runs = list(case.glob(f"{request.seed:04d}/run-*"))
                if len(runs) == 1:
                    _reconcile(case, runs[0], request, config["worker"], _verify_recovery)
        elif not case.exists():
            pending.append((request, program))
    if any(disposition(row) == "unresolved" for row in _rows(root, directory, config)):
        # Released pre-start reservations no longer appear as unresolved.
        return _rows(root, directory, config)
    open_budget.check_seeds(root, (request.seed for request, _ in pending))
    open_budget.admit(root, allocation, [directory / request.slot for request, _ in pending])
    if pending:
        fixture = config["evidence_class"] == "synthetic"
        if not fixture:
            os.environ.pop("EGL_PLATFORM", None)
            os.environ.update(config["backend_environment"])
        experiments.collect_pairs(pending, directory, workers=2 if fixture else config["workers"],
                                  worker_module=config["worker"])
    return _rows(root, directory, config)


def _settled(rows):
    return bool(rows) and all(disposition(row) in ("valid_failure", "compliant") for row in rows)


def _project(config, rows):
    decision = config["source_admission"]
    bundle = source.project_pairs(rows, margins=decision["margins_m"], resolution=decision["resolution_m"])
    expected = {row["assignment"]["slot"]: row["assignment"]["sampling"]["source_context"] for row in rows}
    for pair in bundle["pairs"]:
        if any(effect["context"] not in (None, expected[effect["provenance"]["slot"]])
               for effect in pair["effects"]):
            pair.update(matched=False, status="offered_context_mismatch")
    if profiles := source.control_options(decision["definitions"]):
        bundle["control_profiles"] = profiles
    return bundle


def _merge(previous, latter):
    return {**previous, "pairs": previous["pairs"] + latter["pairs"],
            "host_validation": previous["host_validation"] + latter["host_validation"],
            "cost_by_native_run": {**previous["cost_by_native_run"], **latter["cost_by_native_run"]}}


def _learning_menu(learning, rounds_left):
    observed = Counter((effect["context"], effect["action"])
                       for pair in learning["pairs"] if pair["matched"] for effect in pair["effects"]
                       if effect["status"] == "observed" and effect["source_compliant"])
    needed = {context: max(0, 2 - min(observed[context, action] for action in CANDIDATES))
              for context in CONTEXTS}
    # All arms observe the same support floor. Reserve only enough remaining
    # rounds to give each row its two independent observations.
    return {context: tuple(CANDIDATES) for context in CONTEXTS
            if sum(needed.values()) < rounds_left or needed[context]} or dict.fromkeys(CONTEXTS, tuple(CANDIDATES))


def _learn(root, config, block, arm, rounds, selection, initial):
    kind = config["evidence_class"]
    margins = config["source_admission"]["margins_m"]
    design = _design(margins, high_minimums=config["plan"].get("sampling_high_minimums_m"))
    learning = initial
    audits = []
    for number, panel in enumerate(rounds, start=1):
        directory = _directory(root, block, "learning", arm, number)
        model = EffectModel(design, learning=source._fit_rows(learning, "learning", kind))
        offers = (_learning_menu(learning, len(rounds) - number + 1) if kind == "native"
                  else dict.fromkeys(panel, tuple(CANDIDATES)))
        directions = source.direction_observations(learning) if "direction_review" in config["plan"] else None
        ranks = _rank_pairs(model, arm, offers, directions)
        choice = {"block": block, "arm": arm, "round": number,
                  "candidates": [{**asdict(rank), "layout": panel[rank.context][0]} for rank in ranks],
                  "selected_context": ranks[0].context, "selected_layout": panel[ranks[0].context][0]}
        freeze_json(directory / "choice.json", choice)
        future = {context: [future[context][0] for future in rounds[number:]] for context in CONTEXTS}
        available = {context: [panel[context][0], *future[context]] for context in CONTEXTS}
        rows = _run_slots(root, directory, config, f"{block}:learning:{arm}",
                          _source_jobs(config, block, "learning", {ranks[0].context: panel[ranks[0].context]},
                                       arm=arm, label=f"r{number}"))
        if not _settled(rows):
            return None
        observed = _project(config, rows)
        expanded = _merge(learning, observed)
        before, after = [[effect for pair in data["pairs"] if pair["matched"] for effect in pair["effects"]]
                         for data in (learning, expanded)]
        audit = {**choice, "before": _support_forecast(before, available, len(rounds) - number + 1, selection),
                 "after": _support_forecast(after, future, len(rounds) - number, selection),
                 "run_ids": [row["run_id"] for row in rows], "states": [disposition(row) for row in rows]}
        freeze_json(directory / "audit.json", audit)
        audits.append(audit)
        learning = expanded
    arm_path = root / "blocks" / block / "arms" / arm
    source.save_bundle(arm_path / "learning", learning)
    freeze_json(arm_path / "sampling.json", audits)
    return learning


def _deployed(config, asset=None):
    if asset is not None:
        return compile_frozen(asset)
    return source_for("C", **source.control_options(config["source_admission"]["definitions"]))


def _targets(config, block, panel, assets):
    side_view = config["source_admission"]["definitions"].get("retainer_side_view")
    return [(_request(block, "target", arm, layout, goal, "C", str(number), side_view=side_view),
             _deployed(config, assets.get(arm)))
            for (number, layout), goal, arm in product(enumerate(panel, start=1), DIRECTIONS, ROLES)]


def _deployment_check(assets):
    """Read only frozen source-supported first choices, before any target commands."""
    choices = {
        (context, goal): {arm: directional_frozen_decision(
            asset["table"], context, asset["goal_requirements"], goal, True,
        )["action"] for arm, asset in assets.items()}
        for context, goal in product(CONTEXTS, DIRECTIONS)
    }
    # The qualified C shell starts A for +Y and B for -Y when its
    # selector abstains. Recovery is shared by all deployed arms.
    openings = {
        (context, goal): {**{arm: action if action != "C" else ("A" if DIRECTIONS[goal] > 0 else "B")
                             for arm, action in choices[context, goal].items()},
                          "C": "A" if DIRECTIONS[goal] > 0 else "B"}
        for context, goal in choices
    }
    differences = {arm: [list(cell) for cell, actions in openings.items() if actions["DEC"] != actions[arm]]
                   for arm in ROLES if arm != "DEC"}
    substitution = differences["ENT"]
    return {"status": "passed" if substitution and all(differences.values()) else "selection_converged",
            "choices": [{"context": cell[0], "goal": cell[1], "selections": actions, "first_candidates": openings[cell]}
                        for cell, actions in choices.items()],
            "contrasts_with_DEC": differences, "DEC_ENT_legal_candidate_substitution": substitution}


def _opening_commitment(directory, assignment):
    """Read the public program decision and its executed push without host outcome."""
    case = directory / assignment["slot"]
    runs = list(case.glob(f"{assignment['seed']:04d}/run-*/source/program-result.json"))
    if len(runs) != 1:
        return None
    result = read(runs[0]).get("result") or {}
    diagnostics = result.get("policy_diagnostics") or {}
    attempts = diagnostics.get("opening_attempts") or []
    selection = diagnostics.get("frozen_selection") or {}
    if not attempts or attempts[0].get("actual_action_index") is None:
        return None
    return {"action": attempts[0]["candidate"], "context": selection.get("context"),
            "step": attempts[0]["actual_action_index"]}


def _replacement_jobs(root, config, block, panel, assets):
    directory = _directory(root, block, "target")
    registered = read(directory / "schedule.json")
    lookup = {(row["seed"], row["goal"], row["sampling"]["arm"]): row for row in registered}
    decisions, jobs = [], []
    for layout, goal in product(panel, DIRECTIONS):
        dec, ent = (_opening_commitment(directory, lookup[layout[0], goal, role]) for role in ("DEC", "ENT"))
        if not dec or not ent or dec["context"] not in CONTEXTS or dec["context"] != ent["context"]:
            continue
        if dec["action"] == ent["action"]:
            continue
        context = dec["context"]
        alternative = deepcopy(assets["DEC"])
        alternative["table"]["rows"][context] = assets["ENT"]["table"]["rows"][context]
        request = _request(block, "replacement", "DEC-from-ENT", layout, goal, "C", str(len(jobs) + 1),
                           side_view=config["source_admission"]["definitions"].get("retainer_side_view"))
        decisions.append({"slot": request.slot, "seed": layout[0], "goal": goal, "only_context": context,
                          "DEC": dec, "ENT": ent, "reference_slot": lookup[layout[0], goal, "DEC"]["slot"]})
        jobs.append((request, _deployed(config, alternative)))
        if len(jobs) == 2:
            break
    freeze_json(_directory(root, block, "replacement") / "choices.json", decisions)
    return jobs


def _run_block(root, config, block, spec):
    kind = config["evidence_class"]
    margins = config["source_admission"]["margins_m"]
    profiles = source.control_options(config["source_admission"]["definitions"])

    def collect(phase):
        directory = _directory(root, block, phase)
        rows = _run_slots(root, directory, config, f"{block}:{phase}", _source_jobs(config, block, phase, spec[phase]))
        if not _settled(rows):
            return None
        bundle = _project(config, rows)
        source.save_bundle(directory, bundle)
        return bundle

    initial = collect("initialize")
    if initial is None:
        return "initialize_unsettled"
    learning = {arm: _learn(root, config, block, arm, spec["learning"][arm], spec["selection"], initial)
                for arm in ARMS}
    if any(bundle is None for bundle in learning.values()):
        return "learning_unsettled"
    selection = collect("selection")
    if selection is None:
        return "selection_unsettled"
    arm_paths = {arm: root / "blocks" / block / "arms" / arm for arm in ARMS}
    high_minimums = config["plan"].get("sampling_high_minimums_m")
    requirements = config["plan"].get("direction_review", {}).get("requirements")
    assets = {arm: source.freeze_source(bundle, selection, margins=margins, evidence_class=kind,
                                       high_minimums=high_minimums, directional_requirements=requirements, **profiles)
              for arm, bundle in learning.items()}
    for arm, asset in assets.items():
        freeze_json(arm_paths[arm] / "selector.json", asset)
    confirmation = collect("confirmation")
    if confirmation is None:
        return "confirmation_unsettled"
    confirmations = {arm: source.confirm_source(asset, confirmation) for arm, asset in assets.items()}
    for arm, result in confirmations.items():
        freeze_json(arm_paths[arm] / "confirmation.json", result)
    if not all(result["eligible"] for result in confirmations.values()):
        return "confirmation_failed"
    if kind == "native":
        deployment = _deployment_check(assets)
        freeze_json(root / "blocks" / block / "deployment-check.json", deployment)
        if deployment["status"] != "passed":
            return deployment["status"]
    targets = _run_slots(root, _directory(root, block, "target"), config, f"{block}:target",
                         _targets(config, block, spec["target"], assets))
    if not _settled(targets):
        return "target_unsettled"
    replacements = _replacement_jobs(root, config, block, spec["target"], assets)
    replacement_rows = _run_slots(root, _directory(root, block, "replacement"), config, f"{block}:replacement", replacements)
    return "replacement_unsettled" if replacements and not _settled(replacement_rows) else "terminal"


def run(root, *, block=None):
    with _stage_lock(root):
        config = _load(root)
        open_budget.require_open(root)
        approval = root / "authorization.json"
        if config["evidence_class"] == "native" and (
            not approval.is_file() or not _matches_approval(root, config, read(approval))
        ):
            raise ValueError("Native P1 requires separate approval")
        blocks = config["plan"]["blocks"]
        if block is not None and block not in blocks:
            raise ValueError("Unknown registered P1 source block")
        for name, spec in blocks.items():
            if block in (None, name) and not (root / "blocks" / name / "terminal.json").is_file():
                status = _run_block(root, config, name, spec)
                if status in ("confirmation_failed", "selection_converged", "terminal"):
                    freeze_json(root / "blocks" / name / "terminal.json", {"status": status})
                else:
                    return {**report(root, config), "stopped_at": {"block": name, "status": status}}
        return report(root, config)


def _load_files(root, config, block):
    directory = root / "blocks" / block
    return [row for path in sorted(directory.glob("**/schedule.json")) for row in _rows(root, path.parent, config)]


def _target_summary(block, spec, rows):
    assigned = [{"cell": [seed, condition, goal], "role": role, "slot": f"{block}-target-{index}-{goal}-{role}-C"}
                for (index, (seed, condition)), goal, role in product(enumerate(spec["target"], start=1), DIRECTIONS, ROLES)]
    return paired_panel(assigned, {row["assignment"]["slot"]: row for row in rows}, roles=ROLES, match=_match_actions)


def _replacement_summary(root, block, rows):
    path = _directory(root, block, "replacement") / "choices.json"
    by_slot = {row["assignment"]["slot"]: row for row in rows}
    results = []
    for choice in read(path) if path.is_file() else []:
        original, changed = (by_slot.get(choice[key]) for key in ("reference_slot", "slot"))
        joined = {"matched": False} if not (original and changed and original["verified"] and changed["verified"]) else (
            _match_actions(None, None, None, original, {**changed, "partition": original["partition"]})
        )
        actual = _opening_commitment(_directory(root, block, "replacement"), changed["assignment"]) if changed else None
        delta = (int(disposition(changed) == "compliant") - int(disposition(original) == "compliant")
                 if joined["matched"] else None)
        results.append({
            **choice, "original_run_id": original.get("run_id") if original else None,
            "replacement_run_id": changed.get("run_id") if changed else None, "actual_replacement": actual,
            "pair": joined, "compliance_delta": delta,
            "causal_gain": bool(delta == -1 and actual and actual["action"] == choice["ENT"]["action"]
                                and joined.get("actions", {}).get("first_different_command_step")
                                == min(actual["step"], choice["DEC"]["step"])),
        })
    return results


def _ranking_ties(root, block):
    audit_files = [root / "blocks" / block / "arms" / arm / "sampling.json" for arm in ARMS]
    if not all(path.is_file() for path in audit_files):
        return {}
    rankings = {arm: [[(item["context"], item["actions"]) for item in trial["candidates"]]
                      for trial in read(path)] for arm, path in zip(ARMS, audit_files, strict=True)}
    return {arm: rankings[arm] == rankings["DEC"] for arm in ARMS if arm != "DEC"}


def report(root, config=None):
    config = _load(root) if config is None else config
    rows, blocks, costs, worker_only = [], {}, {}, {}
    for block, spec in config["plan"]["blocks"].items():
        actual = _load_files(root, config, block)
        rows.extend(actual)
        registered = sum(value for key, value in config["physical_allocation"].items() if key.startswith(f"{block}:"))
        terminal = root / "blocks" / block / "terminal.json"
        target = _target_summary(block, spec, actual)
        replacement = _replacement_summary(root, block, actual)
        confirmations = {arm: path for arm in ARMS
                         if (path := root / "blocks" / block / "arms" / arm / "confirmation.json").is_file()}
        blocks[block] = {
            "status": read(terminal)["status"] if terminal.is_file() else "pending", "registered": registered,
            "not_started": registered - sum(disposition(row) != "not_started" for row in actual),
            "target_comparison": target, "replacement": replacement,
            "confirmation": {arm: read(path) for arm, path in confirmations.items()},
            "ranking_convergence_with_DEC": _ranking_ties(root, block),
        }
        check = root / "blocks" / block / "deployment-check.json"
        if check.is_file():
            blocks[block]["deployment_check"] = read(check)
        for row in actual:
            if run := row.get("run_id"):
                bound = {key: row.get(key) for key in ("block", "arm", "source_phase", "receipt", *source.PORTABLE_COSTS)}
                if costs.setdefault(run, bound) != bound:
                    raise ValueError(f"Inconsistent bindings for native P1 identity {run}")
            elif row.get("wall_s") is not None:
                worker_only[row["assignment"]["slot"]] = {"receipt": row["receipt"], "wall_s": row["wall_s"]}
    count = Counter(map(disposition, rows))
    registered = sum(config["physical_allocation"].values())
    count["not_started"] = registered - sum(value for key, value in count.items() if key != "not_started")
    totals = {key: sum(row[key] or 0 for row in costs.values()) for key in source.PORTABLE_COSTS}
    totals["wall_s"] += sum(row["wall_s"] for row in worker_only.values())
    real = config["evidence_class"] == "native"
    authorized = real and (root / "authorization.json").is_file()
    gains = {block: {arm: data["target_comparison"]["comparisons"][f"DEC_vs_{arm}"]["net_compliance_bounds"]
                     for arm in ROLES if arm != "DEC"}
             for block, data in blocks.items()}
    causal = sum(any(trial["causal_gain"] for trial in data["replacement"]) for data in blocks.values())
    minimum = all(cell[0] >= 1 for cells in gains.values() for cell in cells.values())
    mean = all(sum(cells[arm][0] for cells in gains.values()) >= 2 * len(blocks) for arm in ROLES if arm != "DEC")
    qualified = (real and all(data["status"] == "terminal" for data in blocks.values()) and minimum and mean
                 and causal >= 2 and not any(
                     row["role"] == "DEC" and row["violation"] for data in blocks.values()
                     for row in data["target_comparison"]["rows"]
                 ))
    contract = config["source_admission"]["definitions"]
    if direction_review := config["plan"].get("direction_review"):
        contract = {**contract, "direction_review": direction_review}
    return {
        "schema": KIND, "registration_id": config["plan"]["id"], "evidence_class": config["evidence_class"],
        "registered": registered, "states": dict(count), "rows": rows, "blocks": blocks,
        "registered_phases": config["physical_allocation"],
        "physical_authority": config["limits"]["physical_launches"] if authorized else 0,
        "inflight": sum(bool(row.get("inflight")) for row in rows),
        "unresolved": count["unresolved"], "violation_slots": sum(_violation(row) for row in rows),
        "pre_dispatch_review": config.get("pre_dispatch_review"),
        "execution_contract": contract,
        "cost_by_native_run": costs, "worker_cost_without_native_run": worker_only,
        "fixture_cost": None if real else totals,
        "real_usage": {"physical_launches": len(costs) if real else 0, "control_steps": totals["steps"] if real else 0,
                       "worker_seconds": totals["wall_s"] if real else 0, **BASE_RESOURCE_LIMITS},
        "d0_admitted": qualified, "gate": {"net_compliance_bounds": gains, "causal_blocks": causal,
                                          "per_block_gain": minimum, "average_gain": mean},
    }


def settle(root, *, close=False, reason=None):
    with _stage_lock(root):
        path = root / "budget.json"
        if path.is_file():
            return read(path)
        config = _load(root)
        outcome = report(root, config)
        stopped = any(block["status"] == "pending" for block in outcome["blocks"].values())
        if close and (outcome["unresolved"] or outcome["inflight"] or (stopped and not reason)):
            raise ValueError("Reconcile unresolved attempts and record the disposition for stopped blocks")
        usage = outcome["real_usage"]
        balance = config["project_remaining_at_start"]
        result = {key: outcome[key] for key in ("registration_id", "registered", "evidence_class", "states",
                                                 "real_usage", "fixture_cost", "d0_admitted", "inflight",
                                                 "unresolved", "violation_slots", "execution_contract")}
        unspent = outcome["physical_authority"] - usage["physical_launches"]
        result.update(status="closed" if close else "active", reason=reason,
                      unspent_physical_allocation=unspent,
                      released_reservation=unspent if close else 0,
                      outstanding_reservation=0 if close else unspent,
                      project_remaining={**balance, "physical_launches": balance["physical_launches"] - usage["physical_launches"]})
        if close:
            freeze_json(path, result)
        return result


def _fixture_worker(case):
    from geoevo.retainer_directional import execute
    from geoevo.retainer_directional_fixture import QualificationFixture

    request = experiments.ExperimentRequest.from_dict(read(case / "request.json"))
    if request.partition not in {f"p1-{phase}" for phase in PHASES}:
        raise ValueError("P1 fixture worker requires a registered P1 slot")
    context = request.sampling.get("source_context") or CONTEXTS[request.seed % 2]

    class Fixture(QualificationFixture):
        def __init__(self, recorder, *, seed, **kwargs):
            super().__init__(recorder, seed=seed, **kwargs)
            self.closed_payload[1] = (.020 if context == "low_y" else .039) + (seed % 5 - 2) * .001
            self.payload = self.closed_payload.copy()

    execute(request, case, adapter_factory=partial(Fixture))


def _snapshot(root, arguments):
    config = _load(root)
    with frozen_run.snapshot_sources(REPO, root / "frozen-source", _modules(config["plan"])) as snapshot:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(snapshot), str(REPO / "src"))),
                   PYTHONDONTWRITEBYTECODE="1", GEOEVO_DIRECTIONAL_REPOSITORY=str(REPO))
        command = [sys.executable, "-m", "geoevo.retainer_p1", "--archive", str(root), "--snapshot", *arguments]
        process = subprocess.run(command, env=env, text=True, capture_output=True, check=False)
    if process.returncode:
        raise ValueError(process.stderr.strip().splitlines()[-1])
    return json.loads(process.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--snapshot", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output-root", type=Path, help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="action")
    proposed = commands.add_parser("plan")
    proposed.add_argument("--config", type=Path, default=PLAN)
    proposed.add_argument("--development-archive", type=Path)
    register = commands.add_parser("prepare")
    register.add_argument("--config", type=Path)
    register.add_argument("--fixture", action="store_true")
    register.add_argument("--admission", type=Path)
    commands.add_parser("approval-template")
    approve = commands.add_parser("authorize")
    approve.add_argument("approval", type=Path)
    launch = commands.add_parser("run")
    launch.add_argument("--block")
    commands.add_parser("report")
    close = commands.add_parser("settle")
    close.add_argument("--close", action="store_true")
    close.add_argument("--reason")
    args = parser.parse_args()
    if args.worker:
        _fixture_worker(args.output_root)
        return
    if args.action == "plan":
        plan = read(args.config)
        allocations, _ = _allocation(plan, fixture=False)
        _design(FIXTURE_MARGINS, high_minimums=plan.get("sampling_high_minimums_m"))
        result = {"plan": plan, "slots": allocations, "limits": _limits(sum(allocations.values())), "authority": 0}
        if args.development_archive:
            result["development_review"] = _replay_development(plan, args.development_archive)
    elif args.archive is None or args.action is None:
        parser.error("Use --archive and a P1 action")
    else:
        root = args.archive.resolve()
        if args.action == "prepare":
            result = prepare(args.config or (FIXTURE_PLAN if args.fixture else PLAN), root, fixture=args.fixture,
                             admission=args.admission)
        elif not args.snapshot:
            result = _snapshot(root, sys.argv[sys.argv.index(args.action):])
        elif args.action == "approval-template":
            config = _load(root)
            if config["evidence_class"] != "native":
                raise ValueError("Only a native P1 registration can request approval")
            result = {**_approval(root, config), "approved_by": "", "approval_ref": ""}
        elif args.action == "authorize":
            result = authorize(root, args.approval)
        elif args.action == "run":
            result = run(root, block=args.block)
        elif args.action == "settle":
            result = settle(root, close=args.close, reason=args.reason)
        else:
            result = report(root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
