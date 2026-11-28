"""Formal D0 same-data and same-budget comparison over the normal worker."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import partial
from inspect import getsource
import json
from math import comb
import os
from pathlib import Path
from statistics import median

from cap_harness.artifacts import atomic_json
from geoevo import (
    experiments,
    open_actor,
    open_actor_ledger,
    open_actor_provider,
    open_budget,
    retainer_source,
)
from geoevo import retainer_effects as effects
from geoevo.alignment_learning import EffectModel
from geoevo.alignment_study import freeze_json
from geoevo.comparison_evidence import endpoint
from geoevo.first_program import _compile, _recover_run
from geoevo.m3_supplement import read, write_frozen
from geoevo.open_compare import _live_worker
from geoevo.open_pilot import _stage_lock
from geoevo.retainer_directional import WORKER_MODULE, execute, public_workorder
from geoevo.retainer_directional_fixture import QualificationFixture
from geoevo.retainer_directional_policy import (
    CANDIDATES,
    DIRECTIONS,
    INSPECTION,
    PUBLIC_FEEDBACK,
    SCORING_VERSION,
    source_for,
)
from geoevo.retainer_directional_score import score
from geoevo.retainer_directional_study import _runtime
from geoevo.retainer_qualification_report import _match_actions, disposition, paired_panel
from geoevo.task_intake import workorder_request

KIND = "geoevo-retainer-d0-v1"
FIXTURE_WORKER = "geoevo.d0_study"
STAGES = ("same-data", "same-budget")
ROLES = ("frozen-effect", "conventional-effect", "parent-program", "shared-handoff", "strong-aspire")
PHASES = {"learning": "p1-learning", "selection": "p1-selection", "confirmation": "p1-confirmation"}
PROPOSALS = 8
ASPIRE_SEARCH_WAVES = (4, 4)
COSTS = ("steps", "tool_calls", "simulator_s", "wall_s")
BACKEND_ENVIRONMENT = {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}
NATIVE_BLOCKS = 6
PRIMARY_COMPARISONS = ("conventional-effect", "shared-handoff", "strong-aspire")


class PendingSource(RuntimeError):
    """A registered source attempt still needs its original terminal evidence."""


def _control(config):
    return {key: config[key] for key in ("c_profile", "control_profile") if config.get(key)}


def closed_p1(archive, *, require_d0=True):
    """Read approved P1 evidence and, for formal D0, also require the aggregate gain gate."""
    from geoevo import retainer_p1

    required = ("Formal D0 requires a closed, admitted native P1 with its authorization" if require_d0 else
                "D1 source preparation requires an authorized closed native P1 archive")
    if any(not (archive / name).is_file() for name in ("registration.json", "budget.json", "authorization.json")):
        raise ValueError(required)
    registration = read(archive / "registration.json")
    settlement = read(archive / "budget.json")
    if (registration.get("evidence_class") != "native" or settlement.get("evidence_class") != "native"
            or settlement.get("status") != "closed" or (require_d0 and settlement.get("d0_admitted") is not True)
            or settlement.get("unresolved") or settlement.get("outstanding_reservation")):
        raise ValueError(required)
    report = retainer_p1._snapshot(archive, ["report"])
    if (report["registration_id"] != settlement["registration_id"]
            or any(report[field] != settlement[field] for field in ("registered", "states", "real_usage", "d0_admitted"))
            or report["states"].get("unresolved")):
        raise ValueError("The P1 decision differs from its native terminal evidence")
    return registration, settlement, report


def prepare(root, config):
    """Freeze the source catalogues, held-out grid, methods and resource ceilings."""
    if config["evidence_class"] not in ("synthetic", "native") or not config["blocks"]:
        raise ValueError("Register an explicit evidence class and at least one independent block")
    kind = config["evidence_class"]
    waves = config.get("aspire_search_waves", [PROPOSALS])
    if waves not in ([PROPOSALS], list(ASPIRE_SEARCH_WAVES)):
        raise ValueError("Strong ASPIRE needs eight candidate slots across its registered search waves")
    seen = set(config.get("excluded_layouts", ()))
    if kind == "native":
        from geoevo.d0_preflight import partition_index
        from geoevo.retainer_p1 import _allocation

        seen.update(set().union(*partition_index().values()))
        if len(config["blocks"]) != NATIVE_BLOCKS:
            raise ValueError("Register six new independent formal D0 blocks")
        p1 = Path(config["p1_archive"]).resolve()
        origin, close, actual = closed_p1(p1)
        definitions = origin["source_admission"]["definitions"]
        if (definitions["scoring_version"] != SCORING_VERSION or any(
                config.get(key) != definitions.get(key) for key in ("c_profile", "control_profile", "retainer_side_view"))
                or config["margins"] != origin["source_admission"]["margins_m"]
                or config["resolution"] != origin["source_admission"]["resolution_m"]
                or config.get("direction_review") != origin["plan"].get("direction_review")
                or config.get("sampling_high_minimums_m") != origin["plan"].get("sampling_high_minimums_m")):
            raise ValueError("D0 needs the qualified native P1 scoring, control and public readout binding")
        seen.update(origin["formal_excluded_seeds"])
        _, previous_layouts = _allocation(origin["plan"], fixture=False)
        seen.update(previous_layouts)
        bundles = [retainer_source.project_pairs(
            [row for row in actual["rows"] if row["block"] == block and row["source_phase"] == "initialize"],
            margins=config["margins"], resolution=config["resolution"],
        ) for block in origin["plan"]["blocks"]]
        for bundle in bundles:
            retainer_source._checked_pairs(bundle, "prior", kind)
        retainer_source._independent(*bundles)
        prior = _plus(bundles, kind)
        config = {**config, "p1_archive": str(p1), "p1_registration_id": actual["registration_id"],
                  "p1_close": close, "prior_run_ids": sorted(prior["cost_by_native_run"]),
                  "excluded_layouts": sorted(seen), "runtime": _runtime(), "worker": WORKER_MODULE,
                  "backend_environment": BACKEND_ENVIRONMENT}
        actor = config["actor"]
        model_slots = len(config["blocks"]) * len(STAGES) * PROPOSALS
        open_actor.validate_config(actor, slots=model_slots)
        if (actor["backend"] != open_actor_provider.BOUNDED
                or actor["batch_allocation"] != open_actor_ledger.FORMAL_D0
                or Path(actor["batch_ledger"]) != root.resolve() / "actor-ledger.json"
                or not open_actor_provider.study_bounds(actor, model_slots, open_actor_ledger.limits(actor))):
            raise ValueError("Bind one metered model entry per strong ASPIRE candidate to this D0 registration")
        from geoevo import frozen_capability, frozen_versions

        legacy = Path(config.get("legacy_root", frozen_versions.DEFAULT_LEGACY)).resolve()
        parent_capability = frozen_versions._legacy_capability()
        parent_grid = frozen_versions._legacy_grid(frozen_capability.load(parent_capability), legacy)
        if any(not row["verified"] for row in parent_grid.values()):
            raise ValueError("Reconcile the old capability regression panel before registering formal D0")
    physical_slots = {}
    for stage in STAGES:
        planned = 0
        for block, entry in config["blocks"].items():
            panel = entry[stage]
            pools = panel["pools"]
            expected = {"common"} if stage == "same-data" else set(ROLES)
            if set(pools) != expected:
                raise ValueError(f"{block}/{stage} source pools must be shared or role-isolated as registered")
            chances = panel["source_pairs"]
            if type(chances) is not int or chances < 1:
                raise ValueError("Source acquisition requires a positive pair allocation")
            for pool in pools.values():
                if (set(pool) != set(PHASES) or len(pool["learning"]) < chances
                        or any(len(pool[phase]) != len(effects.CONTEXTS) for phase in ("selection", "confirmation"))):
                    raise ValueError("Each method needs the same paired allocation and independent validation panels")
                for phase in PHASES:
                    rows = pool[phase]
                    contexts = {row["context"] for row in rows}
                    if not contexts <= set(effects.CONTEXTS) or (
                        phase != "learning" and contexts != set(effects.CONTEXTS)
                    ):
                        raise ValueError(f"Unknown or missing public contexts in {phase}")
                    for row in rows:
                        if row["seed"] in seen:
                            raise ValueError("Previously seen or sealed layout reused in the registration")
                        seen.add(row["seed"])
                if not panel.get("licensed_source"):
                    planned += 2 * (chances + len(pool["selection"]) + len(pool["confirmation"]))
            if "licensed_source" in panel:
                if stage != "same-data" or set(panel["licensed_source"]) != set(PHASES):
                    raise ValueError("Only same-data may reuse one complete licensed source block")
                for phase, path in panel["licensed_source"].items():
                    bundle = retainer_source.read_bundle(Path(path))
                    retainer_source._checked_pairs(bundle, phase, kind)
                    layouts = {int(seed) for seed in retainer_source._identities(bundle)["layout_id"]}
                    if seen.intersection(layouts):
                        raise ValueError("Licensed source overlaps another registered layout")
                    seen.update(layouts)
            if not panel["targets"] or len(panel["aspire-verifiers"]) != 2:
                raise ValueError("Register held-out targets and independent ASPIRE search/verification layouts")
            if kind == "native" and (len(panel["targets"]) != 4 or panel.get("licensed_source")):
                raise ValueError("Formal D0 uses four fresh target layouts and new independent source blocks")
            for row in (*panel["targets"], *panel["aspire-verifiers"]):
                if row["seed"] in seen:
                    raise ValueError("Target, source and search layouts must remain independent")
                seen.add(row["seed"])
            planned += len(panel["targets"]) * len(DIRECTIONS) * len(ROLES) + PROPOSALS + 1
        physical_slots[stage] = planned
    limits = config["slot_limits"]
    if not (0 < limits["max_steps"] <= 1100 and 0 < limits["timeout_s"] <= 210):
        raise ValueError("Use the registered directional worker limits")
    config = {
        **config, "kind": KIND, "stage_slots": physical_slots, "scoring_version": SCORING_VERSION,
        "methods": list(ROLES), "model_candidate_entries_per_panel": PROPOSALS,
    }
    freeze_json(root / "registration.json", config)
    if kind == "synthetic":
        _register_budget(root, config, {"physical_launches": 0})
    else:
        retainer_source.save_bundle(root / "p1-prior", prior)
        freeze_json(root / "old-regression.json", {"parent": asdict(parent_capability), "rows": parent_grid})
    return {"id": config["id"], "stage_slots": physical_slots, "physical_authority": 0,
            "evidence_class": kind}


def _limits(config):
    count = sum(config["stage_slots"].values())
    return {"physical_launches": count, "control_steps": count * config["slot_limits"]["max_steps"],
            "worker_seconds": count * config["slot_limits"]["timeout_s"]}


def _register_budget(root, config, parent):
    fixture = config["evidence_class"] == "synthetic"
    limits = _limits(config)
    freeze_json(root / open_budget.CONFIG, {
        "id": config["id"], "evidence_class": config["evidence_class"],
        "physical_allocation": config["stage_slots"], "limits": dict.fromkeys(limits, 0) if fixture else limits,
        "formal_excluded_seeds": config.get("excluded_layouts", []), "project_remaining_at_start": parent,
        **({"fixture_launches": limits["physical_launches"]} if fixture else {}),
    })


def approval_template(root):
    config = read(root / "registration.json")
    return {"kind": KIND, "registration": config, "limits": _limits(config),
            "model_limits": open_actor_ledger.limits(config["actor"]) if config.get("actor") else None,
            "approved_by": "", "approval_ref": ""}


def authorize(root, approval):
    """Bind formal D0 only after verified P1 admission and a fresh resource approval."""
    config = read(root / "registration.json")
    binding = approval_template(root)
    if (config["evidence_class"] != "native" or any(
        approval.get(key) != binding[key] for key in ("kind", "registration", "limits", "model_limits")
    ) or any(type(approval.get(key)) is not str or not approval[key].strip()
             for key in ("approved_by", "approval_ref"))):
        raise ValueError("D0 needs a matching independent authorization")
    if "runtime" in config and config["runtime"] != _runtime():
        raise ValueError("The actual D0 runtime differs from the registered runtime")
    parent = Path(config["parent_settlement"]).resolve()
    balance = open_budget.closed_project_balance(read(parent))
    if (read(Path(config["p1_archive"]) / "budget.json") != config["p1_close"]
            or balance["physical_launches"] < _limits(config)["physical_launches"]
            or any(amount > config["p1_close"]["project_remaining"].get(key, -1) for key, amount in balance.items())):
        raise ValueError("D0 needs its original P1 decision and a current closed project balance")
    actor = config["actor"]
    scope = open_actor_ledger.FORMAL_D0
    model_limits = binding["model_limits"]
    with _stage_lock(root):
        journal = root / "actor"
        freeze_json(root / "actor-ledger.json", {
            "schema": 1, "scope": scope, "limits": model_limits, "allocations": {scope: model_limits},
            "journals": {scope: "actor"}, "parent_budget": str(parent),
            "project_remaining_at_start": {key: balance[field] for key, field in open_actor_ledger.PROJECT_FIELDS.items()},
        })
        freeze_json(journal / "registration.json", {"actor": actor})
        gateway = open_actor.capabilities(journal)
        if not gateway["admitted"]:
            return {"id": config["id"], "physical_authority": 0, "provider": gateway}
        _register_budget(root, config, balance)
        freeze_json(root / "authorization.json", approval)
        freeze_json(root / "provider-capabilities.json", gateway)
        freeze_json(root / "budget.json", {"status": "active"})
    return {"id": config["id"], "physical_authority": _limits(config)["physical_launches"], "provider": gateway}


def _read_job(root, job, kind, *, reconcile=False):
    directory = root / job["directory"]
    request = experiments.ExperimentRequest.from_dict(job["request"])
    case = directory / request.slot
    receipt = case / "receipt.json"
    row = {"state": "unresolved" if case.exists() or open_budget.registered(root, case) else "not_started",
           "evidence_class": kind}
    if reconcile and case.exists() and not receipt.is_file() and not _live_worker(case):
        _recover_run(case, request, worker=FIXTURE_WORKER if kind == "synthetic" else WORKER_MODULE)
    if receipt.is_file():
        program = Path(root / job["program"])
        worker = FIXTURE_WORKER if kind == "synthetic" else WORKER_MODULE
        if read(receipt)["worker_module"] != worker:
            raise ValueError("D0 receipt differs from the registered worker")
        row = endpoint(receipt, assignment=job["request"], program=program, score=score, evidence_class=kind)
        if row["verified"]:
            diagnostics = read(Path(row["pair"]))["public_policy_diagnostics"] or {}
            row["actual_opening_actions"] = [
                {"candidate": attempt["candidate"], "step": attempt["actual_action_index"]}
                for attempt in diagnostics.get("opening_attempts", []) if attempt["actual_action_index"] is not None
            ]
            terminal = row["workorder_execution"]["terminal"]
            row["real_successor"] = {"completed": terminal["successor_success"], "handoff": row["workorder_execution"]["handoff"]}
            row["actual_decision"] = diagnostics.get("frozen_selection")
    elif case.exists():
        partial_runs = list(case.glob(f"{request.seed:04d}/run-*"))
        if len(partial_runs) > 1:
            raise ValueError("Multiple original runs occupy one D0 assignment")
        if partial_runs:
            run, = partial_runs
            cost = open_budget.partial_cost(run)
            row.update(run_id=run.name, run=str(run), receipt=None, steps=cost.get("steps_executed"),
                       simulator_s=cost.get("simulator_duration_s"), tool_calls=cost.get("tool_calls"),
                       wall_s=cost.get("wall_s"))
    return {**row, "assignment": job["request"], "phase": job["phase"], "role": job["role"],
            "source_block": job["block"], "source_run_ids": job["source_run_ids"],
            "registered_disposition": disposition(row)}


def _job(root, config, stage, block, role, phase, layout, goal, action, program, source_ids=(), *, slot=None):
    directory = root / stage / block / role / phase
    slot = slot or f"{layout['seed']}-{goal}-{action}"
    sampling = {"public_context": layout.get("context")} if config["evidence_class"] == "synthetic" else None
    if config.get("retainer_side_view") is True:
        sampling = {"retainer_side_view": True}
    request = workorder_request(
        WORKER_MODULE, public_workorder(goal), slot=slot, seed=layout["seed"], condition=layout["condition"],
        q="closed_entry", u=action, partition=PHASES.get(phase, f"d0-{phase}"),
        sampling=sampling,
        **config["slot_limits"],
    )
    frozen = directory / "programs" / f"{slot}.py"
    write_frozen(frozen, program.encode())
    job = {"directory": str(directory.relative_to(root)), "program": str(frozen.relative_to(root)),
           "request": request.to_dict(), "source_run_ids": list(source_ids), "phase": phase,
           "role": role, "block": block}
    freeze_json(directory / "registered" / f"{slot}.json", job)
    return job


def _execute_jobs(root, config, stage, jobs):
    kind = config["evidence_class"]
    worker = FIXTURE_WORKER if kind == "synthetic" else WORKER_MODULE
    by_directory = defaultdict(list)
    for job in jobs:
        case = root / job["directory"] / job["request"]["slot"]
        if not case.exists():
            if open_budget.registered(root, case):
                open_budget.release_unsubmitted(root, case)
            by_directory[case.parent].append(job)
    for directory, upcoming in by_directory.items():
        open_budget.check_seeds(root, (item["request"]["seed"] for item in upcoming))
        open_budget.admit(root, stage, [directory / item["request"]["slot"] for item in upcoming])
        experiments.collect_pairs(
            [(experiments.ExperimentRequest.from_dict(item["request"]),
              (root / item["program"]).read_text(encoding="utf-8")) for item in upcoming],
            directory, workers=2 if kind == "synthetic" else 1, worker_module=worker,
        )
    return [_read_job(root, job, kind, reconcile=True) for job in jobs]


def _bundle(root, config, stage, block, role, phase, layouts):
    jobs = [
        _job(root, config, stage, block, role, phase, row, INSPECTION, action, source_for(action, **_control(config)))
        for row in layouts for action in CANDIDATES
    ]
    results = _execute_jobs(root, config, stage, jobs)
    if any(row["registered_disposition"] == "unresolved" for row in results):
        raise PendingSource(f"Reconcile the original {block}/{role}/{phase} source receipts")
    return retainer_source.project_pairs(results, margins=config["margins"], resolution=config["resolution"])


def _plus(bundles, kind):
    return {"schema": retainer_source.SCHEMA, "evidence_class": kind,
            "pairs": [pair for item in bundles for pair in item["pairs"]],
            "host_validation": [row for item in bundles for row in item["host_validation"]],
            "cost_by_native_run": {key: value for item in bundles for key, value in item["cost_by_native_run"].items()}}


def _public_examples(bundle):
    return [effect for pair in bundle["pairs"] for effect in pair["effects"] if effect["status"] == "observed"]


def _choose(role, opportunities, previous, config):
    contexts = [row["context"] for row in opportunities]
    if role == "frozen-effect":
        from geoevo.retainer_p1 import _rank_pairs

        data = retainer_source._fit_rows(previous, "learning", config["evidence_class"])
        model = EffectModel(effects._design(config["margins"], high_minimums=config.get("sampling_high_minimums_m")),
                            learning=data)
        directions = retainer_source.direction_observations(previous) if config.get("direction_review") else None
        rank = _rank_pairs(model, "DEC", dict.fromkeys(contexts, CANDIDATES), directions)
        return next(row for row in opportunities if row["context"] == rank[0].context), [asdict(row) for row in rank]
    if role == "conventional-effect":
        counts = {context: sum(row["context"] == context for row in _public_examples(previous)) for context in contexts}
        chosen = min(opportunities, key=lambda row: (counts[row["context"]], row["seed"]))
    elif role == "shared-handoff":
        chosen = min(opportunities, key=lambda row: (row["context"] != "high_y", row["seed"]))
    elif role == "strong-aspire":
        if config["evidence_class"] == "native":
            failures = Counter(effect["context"] for pair in previous["pairs"] for effect in pair["effects"]
                               if not effect["source_compliant"])
            chosen = min(opportunities, key=lambda row: (-failures[row["context"]], row["seed"]))
        else:
            chosen = min(opportunities, key=lambda row: (row["condition"] != "returning", row["seed"]))
    else:
        chosen = opportunities[0]
    return chosen, []


def _acquire(root, config, stage, block, role, pool, chances, prior=None):
    work = root / stage / block / role / "evidence"
    available, bundles, selections = list(pool["learning"]), [], []
    exposures = Counter()
    for number in range(chances):
        previous = _plus(([prior] if prior else []) + bundles, config["evidence_class"])
        opportunities = available
        if config["evidence_class"] == "native":
            required = {context: max(0, 2 - exposures[context]) for context in effects.CONTEXTS}
            if chances - number <= sum(required.values()):
                opportunities = [row for row in available if required[row["context"]]]
        chosen, rank = _choose("frozen-effect" if role == "common" else role, opportunities, previous, config)
        decision = {"round": number + 1, "opportunities": opportunities.copy(), "chosen": chosen,
                    "candidate_pair": list(CANDIDATES), "criterion_ranking": rank}
        freeze_json(work / f"round-{number + 1}.json", decision)
        available.remove(chosen)
        exposures[chosen["context"]] += 1
        block_bundle = _bundle(root, config, stage, block, role, "learning", [chosen])
        decision["actual_run_ids"] = list(block_bundle["cost_by_native_run"])
        bundles.append(block_bundle)
        selections.append(decision)
    all_data = {"learning": _plus(bundles, config["evidence_class"])}
    for phase in ("selection", "confirmation"):
        all_data[phase] = _bundle(root, config, stage, block, role, phase, pool[phase])
    for phase, bundle in all_data.items():
        retainer_source.save_bundle(work / phase, bundle)
    freeze_json(work / "acquisition.json", {"maximum_pairs": chances, "rounds": selections})
    return all_data


def _same_data_from_source(root, config, stage, block, paths):
    all_data = {phase: retainer_source.read_bundle(Path(paths[phase])) for phase in PHASES}
    for phase, bundle in all_data.items():
        retainer_source._checked_pairs(bundle, phase, config["evidence_class"])
        retainer_source.save_bundle(root / stage / block / "common" / "evidence" / phase, bundle)
    return all_data


def _public_data(data):
    return {phase: retainer_source._public_bundle(bundle) for phase, bundle in data.items()}


def _source_ids(data):
    return sorted({run for bundle in data.values() for run in bundle["cost_by_native_run"]})


_SIMPLE_SELECTION = """
def select_retainer_opening(report, goal):
    reading = read_opening(report, get_observation("agentview"), "d0_entry")
    valid = reading["sampled_step"] == reading["step"] and reading["opening_m"] == 0.
    context = retainer_context(reading["payload_m"], valid)
    action = "C" if context is None else choices.get(context, "C")
    return {"action": action, "context": context, "observation_id": reading["id"],
            "reason": method if action != "C" else "insufficient_public_support",
            "support_run_ids": support.get(context, []) if action != "C" else []}
"""


def _simple_method(data, method, config):
    by_context = defaultdict(list)
    for phase in ("prior", "learning"):
        for row in _public_examples(data.get(phase, {"pairs": []})):
            by_context[row["context"]].append(row)
    choices, support = {}, {}
    for context, evidence in by_context.items():
        groups = {action: [row for row in evidence if row["action"] == action] for action in CANDIDATES}
        scores = []
        for action, rows in groups.items():
            observed = [row for row in rows if row["source_compliant"]]
            if not observed:
                continue
            if method == "conventional-effect":
                # Rank mean public geometry independently for the two effects.
                utility = (median(row["public"]["clearance_m"] for row in observed),
                           median(row["public"]["opening_m"] for row in observed))
            else:
                # Reuse the common verified open-state handoff and prioritize stable delivery.
                if not all(row["readiness"]["public"] for row in observed):
                    continue
                utility = (-median(row["cost_steps"] for row in observed),)
            scores.append((utility, action, [row["provenance"]["run_id"] for row in observed]))
        if scores:
            _, choices[context], support[context] = max(scores)
    reader = _SIMPLE_SELECTION
    if config.get("control_profile") and config.get("c_profile"):
        reader = reader.replace('read_opening(report, get_observation("agentview"), "d0_entry")',
                                'fresh_opening(report, "d0_entry")')
    selector = "\n\n".join((f"choices = {choices!r}\nsupport = {support!r}\nmethod = {method!r}",
                            getsource(effects.retainer_context), reader))
    return source_for("C", selector_source=selector, **_control(config))


class OfflineAspire:
    """Program-revision provider for the registered K=8 source search rehearsal."""

    def propose(self, *, public, parent, count):
        if count != PROPOSALS:
            raise ValueError("The fixture provider uses the registered eight whole-program variations")
        observed = _public_examples(public["learning"])
        ranked = sorted(CANDIDATES, key=lambda action: sum(
            row["source_compliant"] for row in observed if row["action"] == action
        ), reverse=True)
        variants = [parent]
        for action in ranked:
            for natural_feedback in (True, False):
                if natural_feedback:
                    variant = parent.replace('first = "A" if side is None or side > 0 else "B"', f"first = {action!r}")
                else:
                    variant = source_for(action)
                variants.append(variant)
        variants.extend((
            parent.replace("max_steps=65", "max_steps=75", 1),
            parent.replace("max_steps=65", "max_steps=55", 1),
            parent.replace("max_steps=65", "max_steps=60", 1),
        ))
        return [{"id": f"p{index + 1}", "source": variant, "origin": "offline_whole_program_revision"}
                for index, variant in enumerate(variants)]


class BoundedAspire:
    """Freeze one licensed prompt per candidate and resolve submissions by original identity."""

    def __init__(self, root, stage, block):
        self.root = root / "actor"
        self.panel = f"{stage}-{block}"

    def propose(self, *, public, parent, count, first=1, feedback=None):
        indices = range(first, first + count)
        slots = [f"{self.panel}-p{index}" for index in indices]
        paths = {}
        for index, slot in zip(indices, slots, strict=True):
            content = {
                "instruction": ("Return one complete legal CaP program. Use the ordinary public work-order "
                                "interface, allow in-request feedback and recovery, preserve a full successor. "
                                "The source verifier evaluates the opening-only request. A source improvement may "
                                "be a different complete procedure, binding, trial or feedback strategy. "
                                "Use only the licensed sources and the parent program."),
                "candidate": index, "licensed_source": public, "parent_program": parent,
            }
            if feedback is not None:
                content["instruction"] += (" The parent program and matched public source trial results can guide "
                                           "a revision, or you can propose a different complete procedure.")
                content["previous_search"] = feedback
            prompt = json.dumps(content, ensure_ascii=False)
            paths[slot] = open_actor.register(self.root, slot, prompt, block=self.panel, arm="strong-aspire", kind="free")
        accounting = open_actor.status(self.root)
        for row in accounting["slots"]:
            if row["slot"] in slots and (row["state"] == "submitted" or row.get("receipt", {}).get("billable_upper")):
                open_actor.reconcile(self.root, row["slot"])
        if any(row["slot"] in slots and row["state"] == "ready" for row in accounting["slots"]):
            open_actor.dispatch_ready(self.root, workers=1, blocks=[self.panel])
        outcomes = {row["slot"]: row for row in open_actor.status(self.root)["slots"] if row["slot"] in slots}
        if (len(outcomes) != len(slots)
                or any(not row.get("receipt") or row["receipt"].get("billable_upper") for row in outcomes.values())):
            raise PendingSource(f"Resolve original strong ASPIRE submissions for {self.panel}")
        return [{"id": f"p{index}", "source": open_actor.source(paths[slot]),
                 "origin": outcomes[slot]["receipt"]["dispatch"]}
                for index, slot in zip(indices, slots, strict=True)]


def _aspire_search(root, config, stage, block, directory, source_ids, layout, entries):
    scored, jobs = [], []
    for row in entries:
        if row["source"] is None:
            scored.append({"candidate": row["id"], "compile": "no_candidate"})
            continue
        status = _compile(directory / "compilation" / row["id"], row["source"])
        scored.append({"candidate": row["id"], "compile": status["status"]})
        if status["status"] == "compiled":
            jobs.append(_job(root, config, stage, block, "strong-aspire", "aspire-search", layout,
                             INSPECTION, "C", row["source"], source_ids, slot=row["id"]))
    runs = _execute_jobs(root, config, stage, jobs)
    by_id = {row["assignment"]["slot"]: row for row in runs}
    for status in scored:
        row = by_id.get(status["candidate"], {})
        status.update(disposition=row.get("registered_disposition"), run_id=row.get("run_id"), cost_steps=row.get("steps"))
    return scored, by_id


def _aspire_winner(scored, entries):
    qualified = [row for row in scored if row["disposition"] == "compliant"]
    selected = min(qualified, key=lambda item: (item["cost_steps"], item["candidate"])) if qualified else None
    return next((row for row in entries if selected and row["id"] == selected["candidate"]), None)


def _revision_parent(scored, entries):
    winner = _aspire_winner(scored, entries)
    if winner:
        return winner
    failed = {row["candidate"] for row in scored if row["run_id"] is not None}
    return next((row for row in entries if row["id"] in failed), None)


def _aspire_public_feedback(scored, runs):
    feedback = []
    for result in scored:
        native = runs.get(result["candidate"], {})
        pair = read(Path(native["pair"])) if native.get("verified") else {}
        public = pair.get("public_policy_diagnostics") or {}
        feedback.append({**result, "actual_opening_actions": native.get("actual_opening_actions", []),
                         "final_public_observation": pair.get("public_samples", {}).get("after_u"),
                         "opening_observations": public.get("opening_hold"),
                         "public_fault": public.get("motion_error")})
    return feedback


def _aspire(root, config, stage, block, public, source_ids, verifiers, provider):
    """Search matched source trials, revise on public feedback, then independently verify."""
    directory = root / stage / block / "strong-aspire"
    parent = source_for("C", **_control(config))
    shared = {phase: public[phase] for phase in ("prior", "learning", "selection") if phase in public}
    waves = config.get("aspire_search_waves", [PROPOSALS])
    entries, scored, feedback = [], [], None
    revision_parent, revision_run_ids, revision_candidates = None, [], set()
    for wave, count in enumerate(waves, start=1):
        first = len(entries) + 1
        manifest = directory / ("proposals.json" if len(waves) == 1 else f"proposals-wave-{wave}.json")
        if manifest.is_file():
            proposals = read(manifest)
        elif feedback is None:
            proposals = provider.propose(public=shared, parent=parent, count=count)
        else:
            proposals = provider.propose(public=shared, parent=revision_parent["source"] if revision_parent else parent,
                                         count=count, first=first, feedback=feedback)
        if [row["id"] for row in proposals] != [f"p{index}" for index in range(first, first + count)]:
            raise ValueError("The provider returned different whole-program candidate identities")
        freeze_json(manifest, proposals)
        wave_scores, runs = _aspire_search(root, config, stage, block, directory, [*source_ids, *revision_run_ids],
                                           verifiers[0], proposals)
        if feedback is not None:
            revision_candidates.update(row["id"] for row in proposals)
        entries.extend(proposals)
        scored.extend(wave_scores)
        if any(row["disposition"] in ("unresolved", "not_started") for row in wave_scores):
            return parent, {"state": "search_pending", "search": scored, "verification": None, "admitted": None}
        if wave < len(waves):
            revision_parent = _revision_parent(scored, entries)
            feedback = {"revision_parent_candidate": revision_parent["id"] if revision_parent else None,
                        "trials": _aspire_public_feedback(wave_scores, runs)}
            revision_run_ids = [row["run_id"] for row in wave_scores if row["run_id"]]
            freeze_json(directory / f"revision-evidence-wave-{wave}.json", feedback)
    freeze_json(directory / "proposals.json", entries)
    winner = _aspire_winner(scored, entries)
    verification = None
    winning_source_ids = [*source_ids, *revision_run_ids] if winner and winner["id"] in revision_candidates else source_ids
    if winner:
        check = _job(root, config, stage, block, "strong-aspire", "aspire-confirm", verifiers[1],
                     INSPECTION, "C", winner["source"], winning_source_ids, slot="independent")
        verification, = _execute_jobs(root, config, stage, [check])
    accepted = verification is not None and verification["registered_disposition"] == "compliant"
    state = "verification_pending" if verification and verification["registered_disposition"] == "unresolved" else (
        "admitted" if accepted else "parent_retained"
    )
    record = {"state": state, "search": scored, "verification": verification, "admitted": winner["id"] if accepted else None,
              "proposal_slots": PROPOSALS, "parent_available": True,
              "consumed_source_run_ids": winning_source_ids if accepted else source_ids}
    if feedback is not None:
        record.update(search_waves=waves, revision_feedback=feedback)
    if state != "verification_pending":
        freeze_json(directory / "library.json", record)
    return winner["source"] if accepted else parent, record


def _panel(root, config, stage, block, panel, provider):
    data = {}
    prior = retainer_source.read_bundle(root / "p1-prior") if config.get("prior_run_ids") else None
    if stage == "same-data":
        common = (_same_data_from_source(root, config, stage, block, panel["licensed_source"])
                  if "licensed_source" in panel else
                  _acquire(root, config, stage, block, "common", panel["pools"]["common"], panel["source_pairs"], prior))
        data = dict.fromkeys(ROLES, common)
    else:
        for role in ROLES:
            data[role] = _acquire(root, config, stage, block, role, panel["pools"][role], panel["source_pairs"], prior)
    methods, programs = {}, {}
    for role, stage_evidence in data.items():
        evidence = {**stage_evidence, "prior": prior} if prior is not None else stage_evidence
        source_ids = _source_ids(evidence)
        public = _public_data(evidence)
        directory = root / stage / block / role
        freeze_json(directory / "licensed-source.json", public)
        program = source_for("C", **_control(config))
        detail = {"state": "frozen", "consumed_source_run_ids": source_ids,
                  "license": str((directory / "licensed-source.json").relative_to(root))}
        if role == "frozen-effect":
            asset = retainer_source.freeze_source(
                evidence["learning"], evidence["selection"], margins=config["margins"],
                evidence_class=config["evidence_class"], prior_bundle=prior,
                high_minimums=config.get("sampling_high_minimums_m"),
                directional_requirements=(config.get("direction_review") or {}).get("requirements"), **_control(config),
            )
            confirmation = retainer_source.confirm_source(asset, evidence["confirmation"])
            freeze_json(directory / "selector.json", asset)
            freeze_json(directory / "confirmation.json", confirmation)
            if confirmation["eligible"]:
                program = effects.compile_frozen(asset)
            detail.update(confirmation=confirmation,
                          state="frozen" if confirmation["eligible"] else "confirmation_failed_parent_retained")
        elif role in ("conventional-effect", "shared-handoff"):
            program = _simple_method(public, role, config)
        elif role == "strong-aspire":
            program, aspire = _aspire(
                root, config, stage, block, public, source_ids, panel["aspire-verifiers"],
                provider if provider is not None else BoundedAspire(root, stage, block),
            )
            detail.update(aspire=aspire, consumed_source_run_ids=aspire.get("consumed_source_run_ids", source_ids))
            if aspire["state"] in ("search_pending", "verification_pending"):
                detail["state"] = "pending"
        status = _compile(directory / "frozen-compilation", program)
        if detail["state"] == "pending":
            return
        if status["status"] != "compiled":
            raise ValueError(f"D0 program failed CaP validation for {role}")
        write_frozen(directory / "frozen.py", program.encode())
        freeze_json(directory / "decision.json", detail)
        methods[role], programs[role] = detail, program
    jobs = [_job(root, config, stage, block, role, "target", layout, goal, "C", programs[role],
                 methods[role]["consumed_source_run_ids"])
            for layout in panel["targets"] for goal in DIRECTIONS for role in ROLES]
    if all(detail["state"] != "pending" for detail in methods.values()):
        _execute_jobs(root, config, stage, jobs)


def run(root, stage, *, provider=None):
    config = read(root / "registration.json")
    if config["kind"] != KIND or stage not in STAGES:
        raise ValueError("Use a registered D0 stage")
    if config["evidence_class"] == "synthetic":
        provider = provider or OfflineAspire()
    else:
        approval = read(root / "authorization.json")
        if any(approval.get(key) != value for key, value in approval_template(root).items()
               if key not in ("approved_by", "approval_ref")):
            raise ValueError("Native D0 registration and approval disagree")
        if provider is not None:
            raise ValueError("Native D0 uses its registered bounded provider journal")
        if "runtime" in config and config["runtime"] != _runtime():
            raise ValueError("The actual D0 runtime differs from the registered runtime")
    with _stage_lock(root):
        open_budget.require_open(root)
        if config["evidence_class"] == "native":
            if stage == "same-budget" and not report(root)["stages"]["same-data"]["primary_effect"]["passed"]:
                raise ValueError("Native same-budget acquisition requires a passed same-data comparison")
            os.environ.pop("EGL_PLATFORM", None)
            os.environ.update(BACKEND_ENVIRONMENT)
        for block, entry in config["blocks"].items():
            try:
                _panel(root, config, stage, block, entry[stage], provider)
            except PendingSource:
                continue
    return report(root)


def _primary_effect(config, assignments, outcomes):
    contrasts = {}
    for block in config["blocks"]:
        panel = paired_panel([row for row in assignments if row["cell"][0] == block], outcomes,
                            roles=ROLES, match=_match_actions)
        violations = {role: sum(row["role"] == role and row["violation"] for row in panel["rows"]) for role in ROLES}
        contrasts[block] = {
            role: {"bounds": panel["comparisons"][f"frozen-effect_vs_{role}"]["net_compliance_bounds"],
                   "added_violations": violations["frozen-effect"] - violations[role]}
            for role in PRIMARY_COMPARISONS
        }
    effects = {}
    for role in PRIMARY_COMPARISONS:
        cells = [block[role] for block in contrasts.values()]
        bounds = [sum(cell["bounds"][side] for cell in cells) / len(cells) for side in (0, 1)]
        known_signs = [1 if lo > 0 else -1 for lo, hi in (cell["bounds"] for cell in cells) if lo > 0 or hi < 0]
        wins, count = known_signs.count(1), len(known_signs)
        effects[role] = {"mean_net_successes_bounds": bounds, "positive_blocks": wins,
                         "negative_blocks": count - wins,
                         "one_sided_sign_p": sum(comb(count, k) for k in range(wins, count + 1)) / 2**count,
                         "passed": bounds[0] >= 2 and all(
                             cell["bounds"][0] > 0 and cell["added_violations"] <= 0 for cell in cells
                         )}
    return {"registered_successes_per_block": 8, "comparisons": effects, "blocks": contrasts,
            "passed": all(row["passed"] for row in effects.values())}


def _aspire_opportunities(stage, blocks, methods, journal):
    receipts = {row["slot"]: row.get("receipt", {}) for row in journal["slots"]} if journal else {}
    result = {}
    for block in blocks:
        entries = [receipts.get(f"{stage}-{block}-p{index}", {}) for index in range(1, PROPOSALS + 1)]
        record = methods.get(f"{block}/strong-aspire/decision.json", {}).get("aspire", {})
        revision_evidence = record.get("revision_feedback", {}).get("trials", [])
        result[block] = {
            "registered_proposals": PROPOSALS,
            "metered_single_entries": sum(receipt.get("entered_calls") == 1 and receipt.get("usage") is not None
                                          and not receipt["bound_violations"] for receipt in entries),
            "physical_search_trials": sum(trial["run_id"] is not None for trial in record.get("search", [])),
            "revision_trials_in_prompt": sum(trial["run_id"] is not None for trial in revision_evidence),
            "independent_verification": (record.get("verification") or {}).get("run_id"),
        }
    return result


def report(root):
    config = read(root / "registration.json")
    kind = config["evidence_class"]
    journal = (open_actor.status(root / "actor")
               if kind == "native" and (root / "actor" / "registration.json").is_file() else None)
    stages, costs, own_runs = {}, {}, set()
    for stage in STAGES:
        base = root / stage
        rows = [_read_job(root, read(path), kind) for path in sorted(base.glob("*/*/*/registered/*.json"))]
        target = [row for row in rows if row["phase"] == "target"]
        stable = {row["assignment"]["slot"] + "/" + row["source_block"] + "/" + row["role"]: row for row in target}
        assignments = []
        for block, panel in config["blocks"].items():
            for layout in panel[stage]["targets"]:
                for goal in DIRECTIONS:
                    for role in ROLES:
                        slot = f"{layout['seed']}-{goal}-C"
                        identity = f"{slot}/{block}/{role}"
                        assignments.append({"cell": [block, layout["seed"], layout["condition"], goal], "role": role,
                                            "slot": identity})
                        if identity not in stable:
                            rows.append({"assignment": {"slot": slot, "seed": layout["seed"], "goal": goal,
                                                        "condition": layout["condition"], "partition": "d0-target"},
                                         "role": role, "phase": "target", "source_block": block,
                                         "state": "not_started", "registered_disposition": "not_started",
                                         "evidence_class": kind})
        comparison = paired_panel(assignments, stable, roles=ROLES, match=_match_actions)
        for row in rows:
            if run := row.get("run_id"):
                own_runs.add(run)
                value = {"receipt": row["receipt"], **{field: row.get(field) for field in COSTS}}
                if costs.setdefault(run, value) != value:
                    raise ValueError("D0 cannot charge a disagreement under the same native identity")
        for path in base.glob("*/*/evidence/*/host.json"):
            for run, row in read(path)["cost_by_native_run"].items():
                value = {field: row.get(field) for field in ("receipt", *COSTS)}
                if costs.setdefault(run, value) != value:
                    raise ValueError("D0 source cost evidence does not match the original receipt")
        launched = sum(row.get("run_id") is not None for row in rows)
        stages[stage] = {
            "registered_target_slots": len(assignments), "registered_execution_slots": config["stage_slots"][stage],
            "execution_native_runs": launched, "execution_unresolved": sum(
                row["registered_disposition"] == "unresolved" for row in rows),
            "rows": rows, "comparison": comparison,
            "methods": {str(path.relative_to(base)): read(path) for path in sorted(base.glob("*/*/decision.json"))},
            "acquisition": {str(path.relative_to(base)): read(path) for path in sorted(base.glob("*/*/evidence/acquisition.json"))},
            "equivalent_pairs": sum((pair.get("actions") or {}).get("equivalence") == "whole_request"
                                    for item in comparison["comparisons"].values() for pair in item["pairs"]),
        }
        if kind == "native":
            stages[stage]["primary_effect"] = _primary_effect(config, assignments, stable)
            if config.get("aspire_search_waves"):
                opportunities = _aspire_opportunities(stage, config["blocks"], stages[stage]["methods"], journal)
                stages[stage]["strong_aspire_opportunities"] = opportunities
                stages[stage]["primary_effect"]["passed"] &= all(
                    item["metered_single_entries"] == PROPOSALS and item["revision_trials_in_prompt"] > 0
                    for item in opportunities.values()
                )
    actor = journal["provider_accounting"] if journal else None
    return {"kind": KIND, "evidence_class": kind, "registration_id": config["id"], "stages": stages,
            "cost_by_native_run": costs, "cost": {field: sum(value[field] or 0 for value in costs.values()) for field in COSTS},
            "project_actual": {"simulator_starts": len(own_runs) if kind == "native" else 0,
                               "model_entries": actor["measured"]["calls"] if actor else 0},
            **({"provider": actor, "old_regression": read(root / "old-regression.json")} if kind == "native" else {}),
            "provider_fixture_entries": sum(len(read(path)) for path in root.glob("*/*/strong-aspire/proposals.json"))
            if kind == "synthetic" else None}


def settle(root, *, close=False, reason=None):
    with _stage_lock(root):
        path = root / "budget.json"
        if path.is_file() and read(path)["status"] == "closed":
            return read(path)
        result = report(root)
        config = read(root / "registration.json")
        inspected = open_budget.inspect(root)
        actor = result.get("provider")
        unresolved = inspected["unresolved_attempts"]
        actor_reserved = sum(sum(actor[key].values()) for key in ("inflight_upper", "terminal_unmetered_upper")) if actor else 0
        if close and (unresolved or actor_reserved):
            raise ValueError("Reconcile original D0 attempts before closing the registered panel")
        stages = {
            name: {"registered": stage["registered_execution_slots"], "native_runs": stage["execution_native_runs"],
                   "target_states": stage["comparison"]["states"], "unresolved": stage["execution_unresolved"]}
            for name, stage in result["stages"].items()
        }
        if close and not reason and any(
            stage["target_states"].get("not_started") or stage["unresolved"] for stage in stages.values()
        ):
            raise ValueError("Record the stopping decision for registered but unstarted D0 slots")
        result = {"status": "closed" if close else "active", "id": config["id"], "reason": reason,
                  "stages": stages, "project_actual": result["project_actual"],
                  "provider_fixture_entries": result["provider_fixture_entries"],
                  "physical_budget": inspected if config["evidence_class"] == "native" else None,
                  "fixture_execution": None if config["evidence_class"] == "native" else {
                      "launches": inspected["physical_launches"], "cost": inspected["observed_cost"],
                  }}
        if config["evidence_class"] == "native":
            parent = read(root / open_budget.CONFIG)["project_remaining_at_start"]
            balance = {**parent, "physical_launches": parent["physical_launches"] - inspected["physical_launches"]}
            for channel, project_key in open_actor_ledger.PROJECT_FIELDS.items():
                balance[project_key] -= actor["measured"][channel]
            result.update(project_remaining=balance, provider=actor, unresolved=unresolved,
                          inflight=int(bool(actor_reserved)), outstanding_reservation=0 if close else
                          sum(row["reserved_without_proof"] for row in inspected["allocations"].values()),
                          unspent_physical_allocation=_limits(config)["physical_launches"] - inspected["physical_launches"])
        if close:
            atomic_json(path, result)
        return result


def fixture_config(source_block=None, source_arm="DEC"):
    def layouts(start, labels):
        return [{"seed": start + index, "context": context, "condition": condition}
                for index, (context, condition) in enumerate(labels)]

    def panel(start, shared):
        pools = {}
        for index, role in enumerate(("common",) if shared else ROLES):
            offset = start + 10 * index
            pools[role] = {
                "learning": layouts(offset, (("low_y", "retained"), ("high_y", "returning"), ("high_y", "retained"))),
                "selection": layouts(offset + 3, (("low_y", "retained"), ("high_y", "returning"))),
                "confirmation": layouts(offset + 5, (("low_y", "retained"), ("high_y", "returning"))),
            }
        return {"pools": pools, "source_pairs": 2, "targets": layouts(start + 51, (("high_y", "returning"),)),
                "aspire-verifiers": layouts(start + 52, (("high_y", "retained"), ("low_y", "retained")))}

    config = {"id": "d0-third-batch-fixture", "evidence_class": "synthetic", "c_profile": PUBLIC_FEEDBACK,
            "margins": effects.FIXTURE_MARGINS, "resolution": effects.FIXTURE_RESOLUTION,
            "slot_limits": {"max_steps": 1100, "timeout_s": 210},
            "blocks": {"B1": {stage: panel(63000 + 100 * index, stage == "same-data")
                              for index, stage in enumerate(STAGES)}}}
    if source_block:
        block = source_block.resolve()
        config["blocks"]["B1"]["same-data"]["licensed_source"] = {
            "learning": str(block / "arms" / source_arm / "learning"),
            "selection": str(block / "selection"), "confirmation": str(block / "confirmation"),
        }
    return config


def formal_config(p1_archive, parent_settlement, actor, *, registration_id="retainer-d0-formal-v1", first_seed=66001):
    """Lay out six fresh paired panels deterministically from the closed-entry geometry."""
    from itertools import count

    from geoevo.retainer_task import layout

    seed_sequence = count(first_seed)

    def row(context, condition):
        while True:
            seed = next(seed_sequence)
            carrier, _ = layout(seed)
            public_y = carrier[1] + .021
            if (context == "low_y" and public_y <= .026) or (context == "high_y" and public_y >= .031):
                return {"seed": seed, "condition": condition, "context": context}

    def two_layouts(crossed=False):
        ordered = ("returning", "retained") if crossed else ("retained", "returning")
        return [row(context, condition) for context, condition in zip(effects.CONTEXTS, ordered, strict=True)]

    def panel(shared):
        pools = {role: {"learning": [item for number in range(6) for item in two_layouts(crossed=number % 2 == 1)],
                        "selection": two_layouts(), "confirmation": two_layouts()}
                 for role in (("common",) if shared else ROLES)}
        return {"pools": pools, "source_pairs": 6, "targets": two_layouts() + two_layouts(crossed=True),
                "aspire-verifiers": two_layouts()}

    archive = p1_archive.resolve()
    registration = archive / "registration.json"
    origin = read(registration) if registration.is_file() else {}
    admission = origin.get("source_admission", {})
    definitions = admission.get("definitions", {})
    return {"id": registration_id, "evidence_class": "native", "p1_archive": str(archive),
            "parent_settlement": str(parent_settlement.resolve()), "actor": actor,
            **_control(definitions),
            **({"retainer_side_view": True} if definitions.get("retainer_side_view") is True else {}),
            **({"direction_review": origin["plan"]["direction_review"]}
               if "direction_review" in origin.get("plan", {}) else {}),
            "sampling_high_minimums_m": origin.get("plan", {}).get("sampling_high_minimums_m"),
            "margins": admission.get("margins_m"), "resolution": admission.get("resolution_m"),
            "slot_limits": {"max_steps": 1100, "timeout_s": 210},
            "blocks": {f"b{index + 1}": {stage: panel(stage == "same-data") for stage in STAGES}
                       for index in range(NATIVE_BLOCKS)}}


def _worker(case):
    request = experiments.ExperimentRequest.from_dict(read(case / "request.json"))
    context = request.sampling["public_context"]
    if request.partition not in {*PHASES.values(), "d0-aspire-search", "d0-aspire-confirm", "d0-target"}:
        raise ValueError("D0 fixture work order must use a registered study phase")

    def adapter(recorder, **kwargs):
        instance = QualificationFixture(recorder, **kwargs)
        center = .021 if context == "low_y" else .036
        instance.closed_payload[1] = center + (request.seed % 7 - 3) * .001
        instance.payload = instance.closed_payload.copy()
        return instance

    execute(request, case, adapter_factory=partial(adapter))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--spec", type=Path, help="Read the registered stage and source plan")
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--source-block", type=Path)
    parser.add_argument("--source-arm", default="DEC")
    parser.add_argument("--close", action="store_true")
    parser.add_argument("--reason")
    parser.add_argument("action", nargs="?", choices=(
        "prepare", "approval-template", "authorize", "run", "report", "exercise", "settle",
    ))
    args = parser.parse_args()
    if args.worker:
        _worker(args.output_root)
        return
    root = args.archive.resolve()
    if args.action == "prepare":
        result = prepare(root, read(args.spec) if args.spec else fixture_config(args.source_block, args.source_arm))
    elif args.action == "approval-template":
        result = approval_template(root)
    elif args.action == "authorize":
        result = authorize(root, read(args.approval))
    elif args.action == "run":
        result = run(root, args.stage)
    elif args.action == "settle":
        result = settle(root, close=args.close, reason=args.reason)
    elif args.action == "exercise":
        prepare(root, read(args.spec) if args.spec else fixture_config(args.source_block, args.source_arm))
        for stage in STAGES:
            result = run(root, stage)
    else:
        result = report(root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
