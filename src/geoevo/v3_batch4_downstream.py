"""Offline preparation and native evidence review for GeoEvoAgent V3 batch four."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import tomllib

from geoevo import (
    d0_study,
    first_program_worker,
    frozen_capability,
    frozen_versions,
    native_successor,
    open_actor_ledger,
    open_actor_provider,
    retainer_d1_source,
    retainer_qualification,
    retainer_source,
)
from geoevo.alignment_study import freeze_json
from geoevo.comparison_evidence import endpoint
from geoevo.first_program import _compile
from geoevo.m3_supplement import read, write_frozen
from geoevo.retainer_directional import WORKER_MODULE, public_workorder
from geoevo.retainer_directional_policy import DIRECTIONS, INSPECTION, LEFT, PROGRAMS, source_for
from geoevo.retainer_directional_score import score
from geoevo.retainer_qualification_report import disposition
from geoevo.task_intake import workorder_request

REPO = Path(__file__).resolve().parents[2]
ROUTE = REPO / "outputs/framework-integration-pilot/actor"
D1_TEMPLATE = REPO / "configs/geoevo/d1-workorder-preflight.json"
REFERENCE_SEEDS = (65001, 65002)
TARGET_SEEDS = (65101, 65102)
PROVIDER_BOUNDS = {"calls": 1, "input": 50_000, "output": 10_000}
PROMPT_BYTE_LIMIT = 262_144
REPLY_BYTE_LIMIT = 65_536
PROMOTION_CONFIRMATION = "native-promotion-confirmation"


def _actor_terms(limit, allocation):
    return {"backend": open_actor_provider.BOUNDED, "batch_allocation": allocation,
            "limits": limit, "provider_bounds_per_submission": PROVIDER_BOUNDS,
            "application_limits_bytes": {"prompt": PROMPT_BYTE_LIMIT, "reply": REPLY_BYTE_LIMIT},
            "capabilities_required": list(open_actor_provider.REQUIRED_CAPABILITIES),
            "mode": "public_prompt_only", "lookup_key": "original_submission",
            "future_approval_fields": ["provider identity and executable", "model and reasoning",
                                       "aggregate provider bounds", "paid ceiling and identity", "approval reference"],
            "scope": "future_authorization", "experiment_authority": 0}


def provider_review():
    """Read the documented backend contract and local configuration presence without submitting."""
    capability = read(ROUTE / "cli-capability.json")
    settings = read(ROUTE / "provider-configuration.json")
    path = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "config.toml"
    visible = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return {
        "actor": read(D1_TEMPLATE)["actor"]["backend"], "eligible": False,
        "recorded_cli_version": capability["cli_version"],
        "inputs": {
            "aggregate_billed_input": None, "reasoning_inclusive_output": None,
            "automatic_retry_entry_ceiling": None, "terminal_lookup_by_original_submission_with_usage_and_source": None,
            "prompt_byte_limit_is_application_only": True,
        },
        "visible_configuration": {
            "path": str(path),
            "custom_route_names_configured": bool(visible.get("model_providers")),
            "explicit_provider_configured": "model_provider" in visible,
            "provider_environment_presence": {
                row["name"]: bool(os.environ.get(row["name"]))
                for row in settings["permissions"]["provider_environment_presence"]
            },
        },
        "required_capabilities": list(open_actor_provider.REQUIRED_CAPABILITIES),
        "recorded_evidence": [str(ROUTE / name) for name in ("cli-capability.json", "provider-configuration.json",
                                                           "report.md")],
        "external_calls": 0,
    }


def _source_contexts(root, p1_archive, block):
    registration, close, terminal = d0_study.closed_p1(p1_archive, require_d0=False)
    block_report = terminal["blocks"][block]
    if not all(block_report["confirmation"][arm]["eligible"]
               and block_report["confirmation"][arm]["supported_rows"] > 0 for arm in ("DEC", "BAL")):
        raise ValueError("D1 requires independent confirmation for both frozen source contexts")
    admission = registration["source_admission"]
    definitions = admission["definitions"]
    bundles = {}
    confirmation = retainer_source.project_pairs(
        [row for row in terminal["rows"] if row["block"] == block and row["source_phase"] == "confirmation"],
        margins=admission["margins_m"], resolution=admission["resolution_m"],
    )
    assets = {}
    for name, source_arm in (("dec", "DEC"), ("balanced", "BAL")):
        rows = [row for row in terminal["rows"] if row["block"] == block and
                (row["source_phase"] in ("initialize", "selection")
                 or (row["source_phase"] == "learning" and row["arm"] == source_arm))]
        bundles[name] = retainer_source.project_pairs(
            rows, margins=admission["margins_m"], resolution=admission["resolution_m"],
        )
        asset = read(p1_archive / "blocks" / block / "arms" / source_arm / "selector.json")
        if retainer_source.confirm_source(asset, confirmation) != block_report["confirmation"][source_arm]:
            raise ValueError("Frozen D1 source context differs from its independent native confirmation")
        assets[name] = {key: asset[key] for key in ("version", "encoding", "fallback")}
        if "direction_requirements" in asset["table"]:
            assets[name]["direction_requirements"] = asset["table"]["direction_requirements"]
        assets[name]["rows"] = []
        for selected in asset["selection"]:
            if selected["enabled"]:
                context, action = selected["context"], selected["action"]
                support = asset["table"]["rows"][context][action]
                assets[name]["rows"].append({
                    "context": context, "action": action, "selection_run_id": selected["selection_run_id"],
                    "posterior": support["posterior"], "evidence": support["evidence"],
                    **({"directions": support["directions"]} if "directions" in support else {}),
                })
    licenses, contexts = {}, {}
    for name, bundle in bundles.items():
        directory = root / "source" / name
        retainer_source.save_bundle(directory, bundle)
        licenses[name] = str(directory / "public.json")
        contexts[name] = [
            {"run_id": evidence["provenance"]["run_id"], "source_workorder": INSPECTION,
             "source_license": name, "partition": evidence["provenance"]["partition"],
             "layout": int(evidence["provenance"]["layout_id"]), "candidate": evidence["action"],
             "success": evidence["source_compliant"], "public_effect": first_program_worker._public_effect(evidence)}
            for pair in bundle["pairs"] for evidence in pair["effects"] if evidence["provenance"]["run_id"]
        ]
    side_view = public_side_view(row["assignment"] for row in terminal["rows"]
                                if row["block"] == block and row["source_phase"] in (
                                    "initialize", "learning", "selection", "confirmation") and row["verified"])
    return contexts, assets, licenses, {
        "p1_archive": str(p1_archive), "registration_id": terminal["registration_id"],
        "block": block, "closed_balance": close["project_remaining"], "scoring_version": definitions["scoring_version"],
        "control": d0_study._control(definitions),
        **({"retainer_side_view": True} if side_view else {}),
    }


def public_side_view(requests):
    views = {(row.get("sampling") or {}).get("retainer_side_view") is True for row in requests}
    if len(views) > 1:
        raise ValueError("The registered work orders need the same public camera configuration")
    return next(iter(views), None)


def d1_spec(root, parent, *, p1_archive=None, source_block=None, reference_archive=None, actor=None,
            control=None, batch5=False, reference_archives=(), excluded_layouts=(), independent_layouts=None,
            registration_id=None, parent_version_root=None, side_view=None, reference_origin=None,
            current_version_root=None):
    """Freeze two matched first-attempt work orders and an independent reference-only plan."""
    root = root.resolve()
    contexts = {role: {"version": f"d1-{role}-v1", "evidence_class": "native", "rows": []}
                for role in first_program_worker.CONTEXT_ROLES}
    licenses, origin = {}, None
    control = control or {}
    reference_control = control
    if p1_archive is not None:
        if source_block is None:
            raise ValueError("Supply the independently confirmed P1 source block for D1")
        if current_version_root is not None:
            projections, origin = retainer_d1_source.collect(p1_archive, source_block)
            contexts = retainer_d1_source.contexts(projections, retainer_d1_source.historical_programs(parent_version_root))
            for name, (_, _, projection) in projections.items():
                path = root / "source" / name / "public.json"
                freeze_json(path, projection)
                licenses[name] = str(path)
        else:
            rows, assets, licenses, origin = _source_contexts(root, p1_archive.resolve(), source_block)
            if batch5 and independent_layouts is None and control and control != origin["control"]:
                raise ValueError("D1 source and native reference controllers differ")
            control = origin["control"]
            contexts["balanced-effects"]["rows"] = rows["balanced"]
            contexts["balanced-effects"]["effect_asset"] = assets["balanced"]
            contexts["dec-effects"]["rows"] = rows["dec"]
            contexts["dec-effects"]["effect_asset"] = assets["dec"]
            contexts["strong-program-library"]["rows"] = rows["balanced"]
            contexts["strong-program-library"]["programs"] = {action: source_for(action, **control) for action in PROGRAMS}
    targets, bindings, reference_plan = [], {}, []
    target_seeds = native_successor.TARGET_LAYOUTS if batch5 else TARGET_SEEDS
    reference_seeds = native_successor.REFERENCE_LAYOUTS if batch5 else REFERENCE_SEEDS
    if independent_layouts is not None:
        reference_seeds, target_seeds = independent_layouts
        if (len(reference_seeds) != 2 or len(target_seeds) != 2
                or len(set(reference_seeds) | set(target_seeds)) != 4 or not batch5):
            raise ValueError("D1 needs two separate native reference and first-attempt layouts")
    bound_references = [(Path(path).resolve(), read(Path(path) / "registration.json")) for path in reference_archives]
    reference_view = public_side_view(row for _, archive in bound_references for row in archive["requests"])
    source_view = origin.get("retainer_side_view", False) if origin else None
    views = {view for view in (side_view, reference_view, source_view) if view is not None}
    if len(views) > 1:
        raise ValueError("D1 first-attempt, frozen source and native reference camera configurations differ")
    side_view = next(iter(views), False)
    if side_view and independent_layouts is None:
        raise ValueError("The side camera is registered only on the new native D1 design")
    for seed in target_seeds:
        for role in contexts:
            slot = f"{seed}-{role}"
            targets.append(workorder_request(
                WORKER_MODULE, public_workorder(LEFT), slot=slot, seed=seed, condition="returning",
                partition=first_program_worker.PARTITION, q="closed_entry", u="generated",
                sampling={"retainer_side_view": True} if side_view else None,
            ).to_dict())
            bindings[slot] = role
    order = native_successor.REFERENCE_ORDER if batch5 else PROGRAMS
    for seed in reference_seeds:
        for action in order:
            reference_plan.append(native_successor.request(LEFT, "returning", seed, action, first_program_worker.REFERENCE,
                                                           side_view=bool(side_view)))
    references, reference_readback = [], {}
    reference_control = reference_control or control
    reference_programs = None
    if reference_origin is not None:
        reference_origin = reference_origin.resolve()
        reference_programs = native_successor._derived_sources(reference_origin, PROGRAMS, reference_control)
    for action in PROGRAMS:
        program = reference_programs[action] if reference_programs is not None else source_for(action, **reference_control)
        if _compile(root / "reference-compilation" / action, program)["status"] != "compiled":
            raise ValueError(f"Reference {action} does not compile against the public CaP API")
        write_frozen(root / "reference-programs" / f"{action}.py", program.encode())
    if batch5:
        seen = set()
        for archive, registration in bound_references:
            planned = registration["requests"]
            seed = planned[0]["seed"]
            if (seed in seen or seed not in reference_seeds
                    or (independent_layouts is None and registration["control"] != control)
                    or planned != [row for row in reference_plan if row["seed"] == seed]):
                raise ValueError("D1 reference differs from the registered layout, work order or controller")
            rows = native_successor.closed_rows(archive, native_successor.REFERENCE)
            seen.add(seed)
            reference_readback[str(seed)] = {
                "archive": str(archive), "settlement": str(archive / "budget.json"),
                "rows": [{key: row.get(key) for key in ("receipt", "run_id", "disposition", "failed_phase",
                                                       "failure_reason", "steps")} for row in rows],
            }
            if independent_layouts is not None:
                reference_readback[str(seed)]["control"] = registration["control"]
                reference_readback[str(seed)]["reference_support"] = registration.get("reference_support")
            from_same_origin = reference_origin is not None and (
                registration.get("reference_support", {}).get("archive") == str(reference_origin)
            )
            for row in rows:
                program = root / "reference-programs" / f"{row['assignment']['u']}.py"
                if (independent_layouts is None or from_same_origin) and (
                    program.read_bytes() != (archive / "programs" / program.name).read_bytes()
                ):
                    raise ValueError("D1 reference differs from its frozen source")
                if row["disposition"] == "compliant":
                    references.append({"receipt": row["receipt"], "archive": str(archive)})
    elif reference_archive is not None:
        for seed in REFERENCE_SEEDS:
            for request in (row for row in reference_plan if row["seed"] == seed):
                receipt = reference_archive.resolve() / request["slot"] / "receipt.json"
                if not receipt.is_file():
                    continue
                if (read(receipt.with_name("request.json")) != request
                        or receipt.with_name("program.py").read_bytes() !=
                        (root / "reference-programs" / f"{request['u']}.py").read_bytes()):
                    raise ValueError(f"D1 reference differs from the fixed candidate: {receipt}")
                if read(receipt).get("task_success") is True and not read(receipt).get("constraints"):
                    references.append({"receipt": str(receipt)})
                    break
    actor = actor or {
        **read(D1_TEMPLATE)["actor"], "max_calls": len(targets),
        "max_model_input": len(targets) * PROVIDER_BOUNDS["input"],
        "max_model_output": len(targets) * PROVIDER_BOUNDS["output"],
        "max_input_bytes": PROMPT_BYTE_LIMIT, "max_output_bytes": REPLY_BYTE_LIMIT,
    }
    parent_library = {"version": frozen_versions._legacy_capability().version}
    if parent_version_root is not None:
        version_root = parent_version_root.resolve()
        decision = read(version_root / frozen_versions.DECISION)
        parent_library = {"version": decision["active_version"], "version_root": str(version_root)}
    current = {}
    if current_version_root is not None:
        version_root = current_version_root.resolve()
        current = {"source_contract": retainer_d1_source.CONTRACT, "current_library": {
            "version": read(version_root / frozen_versions.DECISION)["active_version"], "version_root": str(version_root),
        }}
    return {"id": registration_id or ("retainer-d1-native-four-contexts-v2" if batch5
                                      else "retainer-d1-native-four-contexts-v1"),
            "evidence_class": "native", "actor": actor,
            "parent_settlement": str(parent.resolve()), "parent_library": parent_library,
            "source_origin": origin, "source_licenses": licenses, "contexts": contexts,
            "context_roles": dict(zip(contexts, contexts, strict=True)), "requests": targets,
            "context_by_slot": bindings, "references": dict.fromkeys(bindings, references), **current,
            **({"excluded_layouts": sorted(set(excluded_layouts))} if batch5 else {}),
            "reference_plan": {"requests": reference_plan, "control": reference_control,
                               "program_root": str(root / "reference-programs"),
                               **({"needs_closed_archives": True, "reference_layouts": list(reference_seeds),
                                   "archive_readback": reference_readback} if batch5 else {}),
                               "authority": 0, "stop_after_each_layout_has_a_verified_compliant_reference": True,
                               "limits": {"physical_launches": len(reference_plan), "control_steps": 1100 * len(reference_plan),
                                          "worker_seconds": 210 * len(reference_plan)}}}


def _legacy_readback(legacy):
    item = frozen_versions._legacy_capability()
    grid = frozen_versions._legacy_grid(frozen_capability.load(item), legacy)
    if any(not row["verified"] for row in grid.values()):
        raise ValueError("The original native retainer grid is incomplete")
    return item, grid


def _synthetic_readback():
    lineage = REPO / "outputs/v3-batch3/versions/round-2/append"
    rows = []
    for _, decision, candidate in frozen_versions._version_chain(lineage):
        rows.append(frozen_versions._append_cell(
            candidate, lineage, Path(decision["fixture_archive"]), decision["assignment"]["slot"],
        ))
    historical = read(REPO / "outputs/v3-batch3/version-coverage.json")["by_native_run"].values()
    return {"deployed_cells": rows, "deployed_cost": frozen_versions._cost(rows),
            "historical_campaign": frozen_versions._cost([row for row in historical if row["evidence_class"] == "synthetic"])}


def _independent_successor(verification, parent, candidate_archives, excluded):
    registration = read(verification / "registration.json")
    authority = read(verification / "authorization.json")
    closing = read(verification / "budget.json")
    if (registration["evidence_class"] != "native" or registration["partition"] != PROMOTION_CONFIRMATION
            or registration["parent_version"] != parent.version or authority["registration"] != registration
            or not authority.get("approval_ref") or closing["registration_id"] != registration["id"]
            or closing["status"] != "closed" or closing.get("unresolved") or closing.get("outstanding_reservation")):
        raise ValueError("Use the original separately approved and closed native promotion confirmation")
    origin = Path(registration["candidate_archive"]).resolve()
    candidate = candidate_archives.get(str(origin))
    program_id = registration["program"]
    goal, condition = registration["goal"], registration["condition"]
    if (candidate is None or program_id not in PROGRAMS or goal not in DIRECTIONS
            or not registration["new_version"] or registration["new_version"] == parent.version
            or registration["scoring_version"] != candidate["scoring_version"]
            or registration["control_profile"] != candidate.get("control_profile")):
        raise ValueError("Confirmation must test the same scoped candidate, controller and scorer")
    program = origin / "programs" / f"{program_id}.py"
    seen, rows = set(), []
    for request in registration["requests"]:
        if (request["seed"] in excluded | seen or request["workorder"] != public_workorder(goal)
                or request["condition"] != condition or request["partition"] != PROMOTION_CONFIRMATION
                or request["u"] != program_id or request["q"] != "closed_entry"
                or request["max_steps"] > 1100 or request["timeout_s"] > 210):
            raise ValueError("Confirmation must use the same work order and independent source-only layouts")
        seen.add(request["seed"])
        receipt = verification / request["slot"] / "receipt.json"
        if not receipt.is_file():
            rows.append({"verified": False, "success": False, "receipt": str(receipt), "seed": request["seed"]})
            continue
        if read(receipt)["worker_module"] != WORKER_MODULE:
            raise ValueError("Promotion must use the normal native direction worker")
        row = endpoint(receipt, assignment=request, program=program, score=score, evidence_class="native")
        if row.get("scoring_version") != registration["scoring_version"]:
            raise ValueError("Confirmation receipt scoring differs from the candidate")
        rows.append(row)
    if len(seen) < 2:
        raise ValueError("Register a full successor confirmation over at least two new independent scope layouts")
    return rows, {
        "version": registration["new_version"], "parent": parent.version, "program": str(program),
        "scope": {"task": parent.task, "goal": goal, "condition": condition, "api": candidate["task_version"]},
        "scoring_version": registration["scoring_version"], "control_profile": registration["control_profile"],
        "c_profile": candidate.get("c_profile"), "registration": str(verification / "registration.json"),
        "dependencies": candidate["modules"], "runtime": str(origin / "runtime.json"),
        "archived_source": str(origin / "frozen-source"), "fallback": "original_scope_only",
    }


def promotion_review(archives, *, legacy=frozen_versions.DEFAULT_LEGACY, verification=None):
    """Recompute native local-candidate evidence and the parent grid under their original bindings."""
    parent, grid = _legacy_readback(legacy)
    dossiers, run_ids, candidate_archives, excluded = [], {}, {}, set()
    for path in archives:
        archive = path.resolve()
        registration = read(archive / "registration.json")
        close = read(archive / "budget.json")
        if registration["evidence_class"] != "native" or close["status"] != "closed":
            raise ValueError("Promotion review reads closed native development and qualification archives")
        candidate_archives[str(archive)] = registration
        excluded.update(registration["formal_excluded_seeds"])
        excluded.update(seed for seeds in registration["layouts"].values() for seed in seeds)
        evidence = retainer_qualification.read_frozen(archive, ["report"])
        if (evidence["registration_status"] != "authorized"
                or close["decisions"] != {stage: value["status"] for stage, value in evidence["decisions"].items()}):
            raise ValueError("The native settlement differs from the archived phase decisions")
        scopes = []
        for program in PROGRAMS:
            selected = [row for stage, result in evidence["stages"].items() if stage != retainer_qualification.TARGET
                        for row in result["rows"] if row["assignment"]["u"] == program and row.get("run_id")]
            verified = [row for row in selected if row["verified"]]
            for row in selected:
                binding = {key: row.get(key) for key in ("receipt", "steps", "scoring_version")}
                if run_ids.setdefault(row["run_id"], binding) != binding:
                    raise ValueError("The same native identity has different program or cost evidence")
            scopes.append({
                "program_id": program, "source": str(archive / "programs" / f"{program}.py"),
                "control_profile": registration.get("control_profile"), "scoring_version": registration["scoring_version"],
                "scope": {"goal": INSPECTION, "layouts": sorted({row["seed"] for row in verified}),
                          "conditions": sorted({row["condition"] for row in verified})},
                "native_states": dict(Counter(map(disposition, selected))),
                "receipts": [{"run_id": row["run_id"], "receipt": row["receipt"], "steps": row["steps"],
                              "condition": row["condition"], "stage": row["partition"],
                              "opening_effect": row["native_score"]["opening_effect"],
                              "terminal": row["workorder_execution"]["terminal"]} for row in verified],
                "independent_selection": close["decisions"].get(retainer_qualification.SOURCE),
                "independent_full_successor_evidence": [],
            })
        dossiers.append({"registration_id": registration["id"], "archive": str(archive),
                         "phases": close["decisions"], "programs": scopes,
                         "target_admission_only": close["decisions"].get(retainer_qualification.TARGET)})
    new_scope_rows, package = (_independent_successor(verification.resolve(), parent, candidate_archives, excluded)
                               if verification is not None else ([], None))
    guarantee = frozen_versions.evaluate_append(list(grid), grid, grid, new_scope_rows)
    for row in new_scope_rows:
        if run_id := row.get("run_id"):
            binding = {key: row.get(key) for key in ("receipt", "steps", "scoring_version")}
            if run_ids.setdefault(run_id, binding) != binding:
                raise ValueError("Independent confirmation reuses another native identity")
    synthetic = _synthetic_readback()
    return {
        "accepted": guarantee["accepted"], "active_version": package["version"] if guarantee["accepted"] else parent.version,
        "reason": ("append_accepted" if guarantee["accepted"] else
                   "independent_full_successor_and_promotion_regression_required" if dossiers else
                   "new_native_candidate_evidence_pending"),
        "old_native_regression": guarantee["old_regression"], "native_candidate_dossiers": dossiers,
        "independent_confirmation": guarantee["independent_source"], "candidate_package": package,
        "synthetic_regression": synthetic,
        "evidence_cost": {"historical_native": frozen_versions._cost(list(grid.values())),
                          "batch_native": {"unique_native_runs": len(run_ids),
                                           "steps": sum(row["steps"] or 0 for row in run_ids.values())},
                          "synthetic_counted_as_native": 0},
    }


def prepare(root, parent, *, p1_archive, source_block=None, native_archives=(), actor=None, d0_actor=None,
            reference_archive=None):
    root = root.resolve()
    route = provider_review()
    freeze_json(root / "provider-review.json", route)
    latest = (read(native_archives[-1] / "registration.json") if native_archives else {})
    spec = d1_spec(root, parent, p1_archive=p1_archive if source_block else None, source_block=source_block,
                   actor=actor, control=d0_study._control(latest), reference_archive=reference_archive)
    freeze_json(root / "d1-spec.json", spec)
    d1 = first_program_worker.prepare(root / "d1", spec)
    formal = d0_study.formal_config(p1_archive, parent, d0_actor or {})
    freeze_json(root / "d0-formal-plan.json", formal)
    physical_plan = {
        stage: sum(2 * (panel[stage]["source_pairs"] + 4) * len(panel[stage]["pools"])
                   + len(panel[stage]["targets"]) * 2 * len(d0_study.ROLES) + d0_study.PROPOSALS + 1
                   for panel in formal["blocks"].values())
        for stage in d0_study.STAGES
    }
    terms = {
        "latest_parent_settlement": str(parent.resolve()), "current_batch_authority": 0,
        "d0": {"registered_authority": 0, "physical_slots_by_stage": physical_plan,
               "physical_limits": {"physical_launches": sum(physical_plan.values()), "control_steps": sum(physical_plan.values()) * 1100,
                                   "worker_seconds": sum(physical_plan.values()) * 210},
               "main_comparisons": list(d0_study.PRIMARY_COMPARISONS),
               "minimum_effect": {"positive_every_block": True, "mean_net_compliant_out_of_8": 2},
               "provider": _actor_terms(open_actor_ledger.D0_LIMITS, open_actor_ledger.FORMAL_D0)},
        "d1": {"registered_authority": 0, "reference_limits": spec["reference_plan"]["limits"],
               "first_execution_limits": read(root / "d1" / "registration.json")["physical_limits"],
               "provider": _actor_terms(open_actor_ledger.limits(spec["actor"]), open_actor_ledger.FIRST_PROGRAM)},
    }
    freeze_json(root / "next-authorization-terms.json", terms)
    return {"d1": d1, "provider": route, "terms": terms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "promotion-review"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--parent", type=Path, default=REPO / "outputs/v3-batch3/physical-settlement.json")
    parser.add_argument("--p1", type=Path, default=REPO / "outputs/v3-batch4/retainer-p1")
    parser.add_argument("--source-block")
    parser.add_argument("--actor", type=Path)
    parser.add_argument("--d0-actor", type=Path)
    parser.add_argument("--reference-archive", type=Path)
    parser.add_argument("--promotion-verification", type=Path)
    parser.add_argument("--native-archive", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(args.output_root, args.parent, p1_archive=args.p1, source_block=args.source_block,
                         native_archives=args.native_archive, actor=read(args.actor) if args.actor else None,
                         d0_actor=read(args.d0_actor) if args.d0_actor else None,
                         reference_archive=args.reference_archive)
    else:
        result = promotion_review(args.native_archive, verification=args.promotion_verification)
        freeze_json(args.output_root / "promotion-review.json", result)
        if result["accepted"]:
            freeze_json(args.output_root / "promotion-candidate.json", result["candidate_package"])
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
