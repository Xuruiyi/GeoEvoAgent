"""Authorized D1 generation at the normal worker's first public reset."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from difflib import SequenceMatcher
from functools import partial
from io import StringIO
import json
import os
from pathlib import Path
import tokenize

from cap_harness.artifacts import atomic_json
from cap_harness.registry import ROBOSUITE_PUBLIC_TOOL_NAMES, SHARED_PUBLIC_TOOL_NAMES
from cap_harness.runtime import _ProgramValidator
from geoevo import (
    experiments,
    first_program,
    frozen_capability,
    open_actor,
    open_budget,
    retainer_d1_source,
    retainer_source,
)
from geoevo import open_actor_ledger as ledger
from geoevo import open_actor_provider as provider
from geoevo.comparison_evidence import endpoint
from geoevo.d0_preflight import partition_index
from geoevo.first_program import _attempt_dir, _compile, _now, _save, _save_text
from geoevo.m3_supplement import read
from geoevo.open_compare import _live_worker
from geoevo.open_pilot import _stage_lock
from geoevo.retainer_direction_review import direction_requirements
from geoevo.retainer_directional import (
    MAX_STEPS,
    SIDE_VIEW,
    TIMEOUT_S,
    WORKER_MODULE,
    execute,
    public_workorder,
)
from geoevo.retainer_directional_fixture import FixtureAdapter
from geoevo.retainer_directional_policy import DIRECTIONS, INSPECTION, LEFT, SCORING_VERSION
from geoevo.retainer_directional_score import score
from geoevo.retainer_directional_study import _runtime
from geoevo.robosuite_bridge import read_public_sample
from geoevo.task_intake import workorder_request

KIND = "geoevo-first-program-worker-v1"
WORKER = "geoevo.first_program_worker"
PARTITION = "d1-first-attempt"
REFERENCE = "d1-independent-reference"
API = "retainer-directional-v1"
CONTEXT_ROLES = ("no-persistent-experience", "balanced-effects", "dec-effects", "strong-program-library")
ARCHIVED_ROUTE = Path("outputs/framework-integration-pilot/actor/report.md")
FIXTURE_SOURCE = Path("outputs/v3-batch2/qualification-independent-source.json")
FIXTURE_REFERENCE = Path("outputs/v3-workorders/directional-fixture/report.json")
NO_CONTROL = "result = {'failed_phase': 'first_generation', 'motion_error': 'no_admitted_program'}\n"
PUBLIC_API = sorted(ROBOSUITE_PUBLIC_TOOL_NAMES | SHARED_PUBLIC_TOOL_NAMES)
BACKEND_ENVIRONMENT = {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}


def _side_view(sampling):
    return (sampling or {}).get("retainer_side_view") is True


def _reference(item, request, kind, *, strict=False, archives=None):
    receipt = Path(item["receipt"]).resolve()
    assignment = read(receipt.with_name("request.json"))
    original = read(receipt)
    allowed = (REFERENCE,) if kind == "native" else (REFERENCE, "directional-fixture")
    if (assignment["partition"] not in allowed or assignment["workorder"] != request.workorder
            or assignment["version"] != request.version
            or assignment["condition"] != request.condition or assignment["seed"] == request.seed
            or _side_view(assignment.get("sampling")) != _side_view(request.sampling)
            or original["worker_module"] != (
                WORKER_MODULE if kind == "native" else "geoevo.retainer_directional_fixture"
            )):
        raise ValueError("Reference must use an independent layout and the same work order and condition")
    program = receipt.with_name("program.py")
    if strict:
        from geoevo import native_successor

        archive = Path(item["archive"]).resolve()
        if archive not in archives:
            archives[archive] = native_successor.closed_rows(archive, REFERENCE)
        row = next((record for record in archives[archive] if record["receipt"] == str(receipt)
                    and record["assignment"] == assignment and record["disposition"] == "compliant"), None)
        if row is None:
            raise ValueError("Reference lacks a compliant row in its closed host-only registration")
    else:
        row = endpoint(receipt, assignment=assignment, program=program, score=score, evidence_class=kind)
    if not (row["verified"] and row["success"] and row["scoring_version"] == SCORING_VERSION):
        raise ValueError("Reference lacks a complete compliant native score")
    tree = ast.parse(program.read_text(encoding="utf-8"))
    calls = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    if strict:
        with (Path(row["run"]) / "trace/events.jsonl").open(encoding="utf-8") as events:
            calls &= {event["name"] for event in map(json.loads, events) if event.get("category") == "program"}
    primitives = sorted(calls & set(PUBLIC_API))
    if not primitives:
        raise ValueError("Reference needs execution through the common public primitives")
    _ProgramValidator().visit(tree)
    return {"run_id": row["run_id"], "layout": row["seed"], "receipt": str(receipt),
            "scoring_version": row["scoring_version"], "public_primitives": primitives,
            **({"archive": str(archive)} if strict else {})}


def _actor_review(actor):
    if actor.get("backend") not in {provider.BOUNDED, provider.FIXTURE}:
        return {
            "registered_backend": actor.get("backend"), "enforcement": "unverified",
            "missing_enforcement": list(provider.REQUIRED_CAPABILITIES),
            "evidence": str(ARCHIVED_ROUTE),
            "documented_gaps": {
                "input": "The prompt byte cap does not bound aggregate billed context.",
                "output": "The turn schema lacks a reasoning-inclusive generation budget.",
                "entries": "Automatic retry entries cannot be bounded by the submitted turn.",
                "recovery": "Recorded terminal events do not guarantee lookup of full usage and source by submission.",
            },
        }
    return {"registered_backend": actor["backend"], "enforcement": "requires_provider_capabilities",
            "expected": list(provider.REQUIRED_CAPABILITIES), "contract": provider.contract(actor)}


def _public_effect(row):
    return {key: row[key] for key in ("public", "window", "readiness", "status", "direction_evidence") if key in row}


def _valid_frozen_effect(asset, known):
    fields = {"version", "encoding", "fallback", "rows"}
    row_fields = {"context", "action", "posterior", "evidence", "selection_run_id"}
    if "direction_requirements" in asset:
        if asset["direction_requirements"] != direction_requirements():
            return False
        fields.add("direction_requirements")
        row_fields.add("directions")
        for row in asset["rows"]:
            masks = row.get("directions", {})
            if set(masks) != set(DIRECTIONS) or any(value is not None and type(value) is not bool for value in masks.values()):
                return False
    return set(asset) == fields and all(
        set(row) == row_fields and row["selection_run_id"] in known and all(item[0] in known for item in row["evidence"])
        for row in asset["rows"]
    )


def preflight(spec):
    """Evaluate work order novelty, independently scored reference, and route requirements."""
    kind = spec["evidence_class"]
    actor = spec["actor"]
    requests = [experiments.ExperimentRequest.from_dict(row) for row in spec["requests"]]
    contexts = spec["contexts"]
    if kind not in {"synthetic", "native"} or len(contexts) < 2 or len({row.slot for row in requests}) != len(requests):
        raise ValueError("Register unique D1 requests and two distinct frozen source contexts")
    open_actor.validate_config(actor, slots=len(requests))
    route = _actor_review(actor)
    expected = provider.FIXTURE if kind == "synthetic" else provider.BOUNDED
    route_ok = actor["backend"] == expected and actor["provider"]["bounds"]["calls"] == 1
    if route_ok:
        route_ok = all(actor["provider"]["bounds"][key] * len(requests) <= value
                       for key, value in ledger.limits(actor).items())
    if kind == "native" and route_ok:
        route_ok = provider.study_bounds(actor, len(requests), ledger.limits(actor))
    bindings = spec["context_by_slot"]
    if set(bindings) != {row.slot for row in requests} or set(bindings.values()) != set(contexts):
        raise ValueError("Bind every frozen context to the registered set of first attempts")
    roles = spec.get("context_roles")
    if roles is not None:
        if set(roles) != set(contexts) or set(roles.values()) != set(CONTEXT_ROLES) or len(roles) != len(CONTEXT_ROLES):
            raise ValueError("Register the four matched native D1 context treatments")
        if kind != "native":
            raise ValueError("The formal D1 context treatments use native evidence")
        if len({_side_view(row.sampling) for row in requests}) != 1:
            raise ValueError("D1 context treatments need the same first-observation cameras")
        targets = Counter((row.seed, row.condition, row.goal, bindings[row.slot]) for row in requests)
        for cell in {key[:3] for key in targets}:
            if any(targets[(*cell, name)] != 1 for name in contexts):
                raise ValueError("Every D1 target cell needs one first attempt for every context")
    source_contract = spec.get("source_contract")
    source_origin = {}
    if source_contract is not None:
        if source_contract != retainer_d1_source.CONTRACT or kind != "native" or roles is None:
            raise ValueError("Use the registered native D1 source contract")
        source_origin = retainer_d1_source.validate(spec)
        if source_origin and source_origin["scoring_version"] != SCORING_VERSION:
            raise ValueError("D1 licensed source uses a different host scoring version")
        if source_origin and any(_side_view(row.sampling) != source_origin["retainer_side_view"] for row in requests):
            raise ValueError("D1 first-attempt public readout differs from the licensed source")
    source_layouts = set()
    licensed = {}
    for name, path in spec.get("source_licenses", {}).items():
        public = read(Path(path))
        permitted = set().union(*(retainer_source.PHASES[phase] for phase in ("prior", "learning", "selection")))
        effects = [effect for pair in public["pairs"] for effect in pair["effects"]
                   if effect["provenance"]["partition"] in permitted]
        if public["schema"] != retainer_source.SCHEMA or public["evidence_class"] != kind or not effects:
            raise ValueError(f"Source license {name} lacks a public projection of the registered evidence class")
        licensed[name] = {effect["provenance"]["run_id"]: effect for effect in effects}
    source_ready = True
    prompt_content_bytes = {}
    for name, experience in contexts.items():
        if (experience.get("evidence_class") != kind or not experience.get("version")
                or not isinstance(experience.get("rows"), list) or "target_feedback" in experience):
            raise ValueError(f"Context {name} must carry source-only experience and provenance")
        allowed = {"version", "evidence_class", "rows", "programs"}
        if roles is not None and roles[name] in ("balanced-effects", "dec-effects"):
            allowed.add("effect_asset")
        if kind == "native" and set(experience) - allowed:
            raise ValueError(f"Context {name} has unexpected input outside the public source schema")
        role = roles.get(name) if roles else None
        if role == "no-persistent-experience":
            if experience["rows"] or experience.get("programs"):
                raise ValueError("No-experience cannot receive persistent source rows or programs")
        else:
            source_ready &= bool(experience["rows"])
        if role == "strong-program-library":
            source_ready &= bool(experience.get("programs"))
        if role in ("balanced-effects", "dec-effects"):
            asset = experience.get("effect_asset")
            source_ready &= bool(asset and asset["rows"])
            if asset:
                known = {row["run_id"] for row in experience["rows"]}
                if not _valid_frozen_effect(asset, known):
                    raise ValueError(f"Effect asset for {name} must cite only its frozen public source runs")
        for row in experience["rows"]:
            if (not row.get("run_id") or row.get("source_workorder") != INSPECTION
                    or not row.get("source_license")
                    or row.get("partition") not in ("source-development", "source-learning", "source-selection",
                                                    "source-qualification", "directional-fixture", "p1-initialize",
                                                    "p1-learning", "p1-selection")
                    or type(row.get("layout")) is not int):
                raise ValueError(f"Context {name} contains an unlicensed or non-source row")
            if kind == "native":
                license_row = licensed.get(row["source_license"], {}).get(row["run_id"])
                if not (license_row and int(license_row["provenance"]["layout_id"]) == row["layout"]
                        and license_row["provenance"]["partition"] == row["partition"]
                        and set(row) <= {"run_id", "source_workorder", "source_license", "partition", "layout",
                                         "candidate", "success", "public_effect"}
                        and row.get("candidate", license_row["action"]) == license_row["action"]
                        and row.get("success", license_row["source_compliant"]) == license_row["source_compliant"]
                        and row.get("public_effect", _public_effect(license_row)) == _public_effect(license_row)):
                    raise ValueError(f"Context {name} differs from the authorized public source projection")
            source_layouts.add(row["layout"])
        for source in experience.get("programs", {}).values():
            _ProgramValidator().visit(ast.parse(source))
        if roles is not None:
            prompt_content_bytes[name] = len(json.dumps(experience, ensure_ascii=False).encode())
            if prompt_content_bytes[name] >= actor["max_input_bytes"]:
                raise ValueError(f"The persistent content for {name} exhausts the public prompt byte limit")
    p1_layouts = set(source_origin.get("excluded_layouts", ()))
    excluded = source_layouts | p1_layouts
    if kind == "native":
        excluded |= set().union(*partition_index().values(), spec.get("excluded_layouts", []))
    panels, reference_cache = {}, {}
    strict_references = kind == "native" and spec.get("reference_plan", {}).get("needs_closed_archives", False)
    for request in requests:
        if (request.partition != PARTITION or request.goal not in DIRECTIONS
                or request.workorder != public_workorder(request.goal)
                or request.max_steps > MAX_STEPS or request.timeout_s > TIMEOUT_S
                or request.seed in excluded or not request.slot.isascii()
                or not request.slot.replace("-", "").replace("_", "").isalnum()):
            raise ValueError(f"Invalid or reused D1 request: {request.slot}")
        parent = spec["parent_library"]
        keys = {name: Path(parent[name]) for name in ("selection_root", "version_root") if parent.get(name)}
        loaded_parent = None
        try:
            loaded_parent = frozen_capability.lookup("retainer", request.goal, request.version,
                                                     condition=request.condition, **keys)
        except frozen_capability.CapabilityError as exc:
            # An unreadable library is different from a readable library lacking this route.
            if "incompatible goal" not in str(exc) and "incompatible api" not in str(exc):
                raise
        reference = spec.get("references", {}).get(request.slot)
        references = reference if isinstance(reference, list) else [reference] if reference else []
        evidence = [_reference(item, request, kind, strict=strict_references, archives=reference_cache)
                    for item in references]
        layouts = {item["layout"] for item in evidence}
        if layouts & ({row.seed for row in requests} | source_layouts | p1_layouts) or len(layouts) != len(evidence):
            raise ValueError("Reference layouts must remain independent of all source and target requests")
        if strict_references and layouts - set(spec["reference_plan"]["reference_layouts"]):
            raise ValueError("Use only the registered independent D1 reference layouts")
        sufficient = len(layouts) >= (2 if roles else 1)
        panels[request.slot] = {
            "parent_has_complete_route": loaded_parent is not None,
            "parent_library": parent,
            "reference": evidence[0] if evidence else None,
            **({"independent_references": evidence} if roles else {}),
            "public_primitives_sufficient": sufficient,
            "context": bindings[request.slot],
        }
        if source_contract is not None:
            current = spec["current_library"]
            active = frozen_capability.lookup("retainer", request.goal, request.version, condition=request.condition,
                                              version_root=Path(current["version_root"]))
            panels[request.slot]["current_delivery"] = {**current, "scope_version": active.version}
    return {"evidence_class": kind, "eligible": source_ready and route_ok and all(
                not row["parent_has_complete_route"] and row["public_primitives_sufficient"] for row in panels.values()),
            "hard_gate": "authorization_required" if kind == "native" else "fixture_only",
            "qualified_source_contexts_available": source_ready, "provider": route, "requests": panels,
            **({"source_gate": {"state": "confirmed" if source_origin else "missing_closed_confirmed_native_p1",
                                "origin": source_origin or None,
                                "formal_d0_gain_required": False}} if source_contract is not None else {}),
            **({"persistent_prompt_content_bytes": prompt_content_bytes} if roles is not None else {})}


def _config(root):
    config = read(root / "registration.json")
    if (config["kind"] != KIND or config["worker"] != WORKER or config["scoring_version"] != SCORING_VERSION
            or config["public_api"] != PUBLIC_API
            or ("runtime" in config and config["runtime"] != _runtime())
            or (config["evidence_class"] == "native" and config["backend_environment"] != BACKEND_ENVIRONMENT)):
        raise ValueError("The original D1 worker, scoring and public primitive set are required")
    return config


def _authority(config):
    return {name: config[name] for name in (
        "kind", "id", "evidence_class", "actor", "requests", "context_by_slot", "contexts",
        "scoring_version", "worker", "physical_limits", "parent_settlement", "preflight", "public_api",
        "excluded_layouts", "parent_library", "references", "source_licenses", "backend_environment",
    )} | {key: config[key] for key in ("context_roles", "source_origin", "source_contract", "current_library",
                                     "reference_plan", "runtime", "provider_route_evidence",
                                     "record_source_citations") if key in config}


def prepare(root, spec):
    review = preflight(spec)
    assignments = {row["slot"]: row for row in spec["requests"]}
    config = {**spec, "kind": KIND, "worker": WORKER, "scoring_version": SCORING_VERSION,
              "requests": assignments, "preflight": review, "public_api": PUBLIC_API,
              "excluded_layouts": spec.get("excluded_layouts", []), "references": spec.get("references", {}),
              "source_licenses": spec.get("source_licenses", {}),
              "backend_environment": BACKEND_ENVIRONMENT,
              "physical_limits": {
                  "physical_launches": len(assignments), "control_steps": sum(r["max_steps"] for r in assignments.values()),
                  "worker_seconds": sum(r["timeout_s"] for r in assignments.values()),
              }}
    if config["evidence_class"] == "native":
        actor = config["actor"]
        if (actor.get("backend") == provider.BOUNDED and
                (actor.get("batch_ledger") != str(root / "actor-ledger.json")
                 or actor.get("batch_allocation") != ledger.FIRST_PROGRAM)):
            raise ValueError("Bind the normal D1 provider to this study's actor ledger")
        config["parent_settlement"] = str(Path(config["parent_settlement"]).resolve())
        config["runtime"] = _runtime()
    else:
        config["parent_settlement"] = None
    with _stage_lock(root):
        _save(root / "registration.json", config)
        if config["evidence_class"] == "synthetic":
            _physical_budget(root, config, {"physical_launches": 0})
    return {"preflight": review, "registration_id": config["id"], "physical_authority": 0}


def _physical_budget(root, config, parent):
    fixture = config["evidence_class"] == "synthetic"
    _save(root / open_budget.CONFIG, {
        "id": config["id"], "evidence_class": config["evidence_class"],
        "physical_allocation": {PARTITION: len(config["requests"])},
        "limits": (dict.fromkeys(config["physical_limits"], 0) if fixture else config["physical_limits"]),
        "formal_excluded_seeds": (sorted(set().union(*partition_index().values(), config.get("excluded_layouts", [])))
                                  if not fixture else []),
        "project_remaining_at_start": parent,
        **({"fixture_launches": len(config["requests"])} if fixture else {}),
    })


def _review_approval(root, config):
    approval = read(root / "authorization.json")
    if (config["evidence_class"] != "native" or not config["preflight"]["eligible"]
            or any(approval.get(key) != value for key, value in _authority(config).items())
            or any(type(approval.get(key)) is not str or not approval[key].strip()
                   for key in ("approved_by", "approval_ref"))):
        raise ValueError("D1 real execution requires a matching independent approval for model and simulator")
    return approval


def authorize(root, path):
    with _stage_lock(root):
        config = _config(root)
        approval = read(path)
        if (config["evidence_class"] != "native" or not config["preflight"]["eligible"]
                or any(approval.get(key) != value for key, value in _authority(config).items())
                or any(type(approval.get(key)) is not str or not approval[key].strip()
                       for key in ("approved_by", "approval_ref"))):
            raise ValueError("D1 real execution requires matching approval and a qualified native work order")
        parent_path = Path(config["parent_settlement"])
        balance = open_budget.closed_project_balance(read(parent_path))
        if balance["physical_launches"] < config["physical_limits"]["physical_launches"]:
            raise ValueError("D1 requires a closed parent with available balance")
        actor_limit = ledger.limits(config["actor"])
        _save(root / "actor-ledger.json", {
            "schema": 1, "scope": ledger.FIRST_PROGRAM, "limits": actor_limit,
            "allocations": {ledger.FIRST_PROGRAM: actor_limit}, "journals": {ledger.FIRST_PROGRAM: "."},
            "parent_budget": str(parent_path), "project_remaining_at_start": {
                key: balance[field] for key, field in ledger.PROJECT_FIELDS.items()
            },
        })
        gateway = open_actor.capabilities(root)
        if not gateway["admitted"]:
            return {"state": "provider_blocked", "capabilities": gateway, "physical_authority": 0}
        _physical_budget(root, config, balance)
        _save(root / "authorization.json", approval)
        _save(root / "provider-capabilities.json", gateway)
        if not (root / "budget.json").is_file():
            _save(root / "budget.json", {"status": "active"})
        return {"state": "authorized", "approval_ref": approval["approval_ref"], "capabilities": gateway}


def _transport(root, config, slot):
    if config["evidence_class"] == "native":
        return None
    fault = "disconnect" if slot == "with-effects" else None
    return first_program._FixtureProvider(root, fault=fault)


def _reconcile_generation(root, config, slot):
    actor_slot = root / "actors" / slot
    receipt = actor_slot / "receipt.json"
    if ((actor_slot / "dispatch.json").is_file()
            and (not receipt.is_file() or read(receipt)["billable_upper"] is not None)):
        open_actor.reconcile(root, slot, fixture_transport=_transport(root, config, slot))


def _side_reset(run):
    camera = read(run / "episode/reset.json")["observation"]["cameras"][SIDE_VIEW]
    return {"camera": SIDE_VIEW, **{key: camera[key] for key in (
        "frame", "timestamp_s", "rgb_shape", "depth_shape", "intrinsics", "camera_pose",
    )}}


def _on_first_observation(root, config, request, case, observation, recorder):
    if recorder.step_count != 0:
        raise ValueError("D1 program preparation must precede any motion")
    directory = _attempt_dir(root, request.slot)
    _save(directory / "assignment.json", {
        "request": request.to_dict(), "request_id": request.slot, "attempt": 0, "permission_id": None,
    })
    context_name = config["context_by_slot"][request.slot]
    experience = config["contexts"][context_name]
    context = {
        "mode": "D1", "evidence_class": config["evidence_class"], "public_workorder": request.workorder,
        "initial_observation": read_public_sample(observation), "source_experience": experience,
        "public_api": config["public_api"], "control_step_limit": request.max_steps,
        "instruction": "Return one complete CaP program using the frozen public task and tools.",
    }
    if config.get("record_source_citations"):
        context["instruction"] += (" When a source example informed the program, cite its public run ID in a "
                                   "standalone comment of the form '# source-run: <run_id>'.")
    if _side_view(request.sampling):
        context["initial_side_view"] = _side_reset(recorder.root)
    _save(directory / "context.json", context)
    actor_slot = open_actor.register(root, request.slot, json.dumps(context, ensure_ascii=False, sort_keys=True),
                                    block=request.slot, arm="D1", kind="complete_program")
    started = (actor_slot / "dispatch.json").is_file()
    delivery = None
    if not started:
        delivery = open_actor.dispatch_ready(root, workers=1, blocks=[request.slot],
                                             fixture_transport=_transport(root, config, request.slot))
    _reconcile_generation(root, config, request.slot)
    receipt_path = actor_slot / "receipt.json"
    source = open_actor.source(actor_slot) if receipt_path.is_file() else None
    generation = read(receipt_path) if receipt_path.is_file() else None
    if source is None:
        _save(directory / "no-control.json", {
            "run_id": recorder.run_id, "reason": "provider_unavailable", "return_status": (
                delivery["status"] if delivery is not None else None),
            "original_submission": read(actor_slot / "dispatch.json")["submission"]
            if (actor_slot / "dispatch.json").is_file() else None,
        })
        return
    compilation = _compile(directory, source)
    if compilation["status"] != "compiled":
        _save(directory / "no-control.json", {
            "run_id": recorder.run_id, "reason": "compile_failed", "original_submission": generation["dispatch"],
        })
        return
    _save_text(directory / "program.py", source)
    _save(directory / "frozen.json", {
        "fixture_submission": generation["dispatch"], "frozen_at": _now(),
        "source": "program.py", "context": "context.json",
    })
    atomic_program = case / ".prepared.py"
    atomic_program.write_text(source, encoding="utf-8")
    atomic_program.replace(case / "program.py")
    atomic_json(case / "first-command-gate.json", {
        "run_id": recorder.run_id, "step": 0, "checked_at": _now(),
        "frozen_at": read(directory / "frozen.json")["frozen_at"],
        "initial_observation": context["initial_observation"],
    })


def _worker(case):
    root = case.parent.parent
    config = _config(root)
    request = experiments.ExperimentRequest.from_dict(read(case / "request.json"))
    if (request.to_dict() != config["requests"][case.name] or not open_budget.registered(root, case)
            or (case / "program.py").read_text(encoding="utf-8") != NO_CONTROL):
        raise ValueError("The worker needs the admitted request and zero-motion entry program")
    if config["evidence_class"] == "native":
        _review_approval(root, config)
    callback = partial(_on_first_observation, root, config, request, case)
    options = {"adapter_factory": FixtureAdapter} if config["evidence_class"] == "synthetic" else {}
    if config["evidence_class"] == "native":
        os.environ.pop("EGL_PLATFORM", None)
        os.environ.update(config["backend_environment"])
    execute(request, case, prepare_program=callback, **options)


def advance(root, slot):
    with _stage_lock(root):
        config = _config(root)
        if not config["preflight"]["eligible"]:
            raise ValueError("The registered D1 work order or model route has not cleared preflight")
        request = experiments.ExperimentRequest.from_dict(config["requests"][slot])
        case = root / "execution" / slot
        if config["evidence_class"] == "native":
            _review_approval(root, config)
        if case.exists():
            if _live_worker(case):
                return _result(root, config, request)
            _reconcile_generation(root, config, slot)
            if not (case / "receipt.json").is_file():
                first_program._recover_run(case, request, worker=WORKER)
            return _result(root, config, request)
        if config["evidence_class"] == "native":
            open_budget.require_open(root)
            balance = open_actor.status(root)["provider_accounting"]
            bounds = config["actor"]["provider"]["bounds"]
            if balance["bound_violations"] or any(
                bounds[key] > balance["remaining_uncommitted"][key] for key in provider.CHANNELS
            ):
                return {"state": "provider_budget_held", "provider": balance}
            gateway = open_actor.capabilities(root)
            if not gateway["admitted"]:
                return {"state": "provider_blocked", "capabilities": gateway}
        if open_budget.registered(root, case):
            open_budget.release_unsubmitted(root, case)
        open_budget.check_seeds(root, [request.seed])
        open_budget.admit(root, PARTITION, [case])
        experiments.run(request, NO_CONTROL, root / "execution", worker_module=WORKER)
        return _result(root, config, request)


def _result(root, config, request):
    slot = request.slot
    directory = _attempt_dir(root, slot)
    case = root / "execution" / slot
    actor = root / "actors" / slot
    dispatch, generation = (read(path) if path.is_file() else None
                            for path in (actor / "dispatch.json", actor / "receipt.json"))
    unexecuted_path = directory / "no-control.json"
    no_control = read(unexecuted_path) if unexecuted_path.is_file() else None
    frozen = (directory / "frozen.json").is_file()
    receipt = case / "receipt.json"
    compilation = directory / "compilation.json"
    context_path = directory / "context.json"
    context = read(context_path) if context_path.is_file() else None
    result = {
        "slot": slot, "state": "not_started", "generation": generation,
        "compilation": read(compilation) if compilation.is_file() else None,
        "execution": None, "submission": dispatch["submission"] if dispatch else None,
        "context": str(context_path) if context else None,
        "source_context": config["context_by_slot"][slot],
        "source_run_ids": [row["run_id"] for row in context["source_experience"]["rows"]] if context else [],
        "frozen_program": str(directory / "program.py") if frozen else None, "no_control": no_control,
    }
    if frozen:
        original_prompt = (actor / "submitted-prompt.txt").read_text(encoding="utf-8")
        generated = (directory / "program.py").read_text(encoding="utf-8")
        if (open_actor.source(actor) != generated
                or original_prompt != json.dumps(context, ensure_ascii=False, sort_keys=True)
                or read(directory / "frozen.json")["fixture_submission"] != result["submission"]):
            raise ValueError("Program or context differs from the original D1 submission")
        if config.get("record_source_citations"):
            source_ids = set(result["source_run_ids"])
            citations = [token.string.removeprefix("# source-run:").strip()
                         for token in tokenize.generate_tokens(StringIO(generated).readline)
                         if token.type == tokenize.COMMENT and token.string.startswith("# source-run:")
                         and not token.line[:token.start[1]].strip()]
            result["generated_source_citations"] = {
                "licensed": sorted(set(citations) & source_ids), "unresolved": sorted(set(citations) - source_ids),
            }
        source_programs = context["source_experience"].get("programs", {})
        if not source_programs and "context_roles" in config:
            strong_context = next(name for name, role in config["context_roles"].items()
                                  if role == "strong-program-library")
            source_programs = config["contexts"][strong_context].get("programs", {})
        if source_programs:
            generated_lines = generated.splitlines()
            ancestor = max(source_programs, key=lambda name: SequenceMatcher(
                a=source_programs[name].splitlines(), b=generated_lines, autojunk=False,
            ).ratio())
            diff = SequenceMatcher(a=source_programs[ancestor].splitlines(), b=generated_lines, autojunk=False)
            new_numbers = [index + 1 for op, _, _, start, end in diff.get_opcodes()
                           if op in {"insert", "replace"} for index in range(start, end)]
            result["generated_code"] = {
                "compared_source_candidate": ancestor,
                "new_lines": [generated_lines[number - 1] for number in new_numbers],
                "new_line_numbers": new_numbers,
            }
    if receipt.is_file():
        if read(receipt)["worker_module"] != WORKER:
            raise ValueError("D1 receipt came from a worker other than the registered backend")
        if frozen and (case / "first-command-gate.json").is_file():
            row = first_program._native(root, slot, evidence_class=config["evidence_class"])
        else:
            row = endpoint(receipt, assignment=request.to_dict(), score=score, evidence_class=config["evidence_class"])
            if row["steps"] and not frozen:
                raise ValueError("D1 made physical progress before freezing the generated program")
        result["execution"] = row
        if frozen and row["verified"]:
            pair = read(Path(row["pair"]))
            if pair["public_samples"]["reset"] != context["initial_observation"]:
                raise ValueError("The prompt's first observation differs from this worker's original reset")
            if _side_view(request.sampling) and context["initial_side_view"] != _side_reset(Path(row["run"])):
                raise ValueError("The prompt's side observation differs from this worker's original reset")
            lines = pair.get("prepared_program_lines_executed")
            if lines is not None and (new_code := result.get("generated_code")):
                new_code["executed_new_line_numbers"] = sorted(set(lines).intersection(new_code["new_line_numbers"]))
        if no_control and row["verified"]:
            if no_control["run_id"] != row["run_id"] or row["steps"] != 0:
                raise ValueError("No-control D1 terminal differs from its original worker")
            result["state"] = ("compilation_failure" if no_control["reason"] == "compile_failed"
                               else "generation_pending" if dispatch and (
                                   generation is None or generation["billable_upper"] is not None
                               ) else "generation_delivery_late" if generation and generation["status"] == "completed"
                               else "generation_failure")
        else:
            result["state"] = ("success" if row["verified"] and row["success"] else
                               "execution_failure" if row["verified"] or row["state"] == "terminal_failure" else
                               "execution_pending")
    elif case.exists() or open_budget.registered(root, case):
        result["state"] = "execution_pending"
        if run := first_program._attempt_run(case):
            evidence = open_budget.partial_cost(run)
            result["execution"] = {
                "run_id": run.name, "run": str(run), "verified": False,
                "steps": evidence.get("steps_executed"), "wall_s": evidence.get("wall_s"),
                "tool_calls": evidence.get("tool_calls"), "simulator_s": evidence.get("simulator_duration_s"),
            }
    return result


def report(root):
    config = _config(root)
    requests = {slot: {"first": _result(root, config, experiments.ExperimentRequest.from_dict(row)), "d2": []}
                for slot, row in config["requests"].items()}
    runs = {outcome["first"]["execution"]["run_id"]: outcome["first"]["execution"]
            for outcome in requests.values() if outcome["first"]["execution"] is not None
            and outcome["first"]["execution"]["run_id"]}
    summary = open_actor.status(root)
    result = {
        "kind": KIND, "evidence_class": config["evidence_class"], "scoring_version": config["scoring_version"],
        "registered_first_slots": len(requests), "requests": requests,
        "first_states": dict(Counter(row["first"]["state"] for row in requests.values())),
        "cost_by_native_run": {key: {field: row.get(field) for field in ("steps", "wall_s", "tool_calls", "simulator_s")}
                               for key, row in runs.items()},
        "provider": summary.get("provider_accounting"), "preflight": config["preflight"],
        "d2": {"state": "separate_authority_required", "new_attempts": 0},
        "project_actual": {
            "simulator_starts": len(runs) if config["evidence_class"] == "native" else 0,
            "model_entries": summary["entered_calls"], "model_usage": summary["real_model_usage"],
        },
    }
    return result


def settle(root, *, close=False, reason=None):
    with _stage_lock(root):
        archive = root / "settlement.json"
        config = _config(root)
        if archive.is_file():
            closed = read(archive)
            if config["evidence_class"] == "synthetic" and (fixture := closed["physical"]) is not None:
                closed["fixture_execution"] = {
                    "launches": fixture["physical_launches"], "cost": fixture["observed_cost"],
                }
                closed["physical"] = None
            return closed
        result = report(root)
        physical = open_budget.inspect(root) if (root / open_budget.CONFIG).is_file() else None
        accounting = result["provider"]
        pending = sum(result["first_states"].get(state, 0)
                      for state in ("generation_pending", "execution_pending"))
        if close and (physical is None or pending or physical["unresolved_attempts"]
                      or any(accounting.get(state, {}).get(field, 0) for state in
                             ("inflight_upper", "terminal_unmetered_upper") for field in provider.CHANNELS)):
            raise ValueError("Reconcile original physical and provider identities before closing D1")
        if close and result["first_states"].get("not_started") and not reason:
            raise ValueError("Record why registered first-attempt slots remain unstarted")
        balance = None
        if physical is not None and config["evidence_class"] == "native":
            balance = read(root / open_budget.CONFIG)["project_remaining_at_start"]
            balance["physical_launches"] -= physical["physical_launches"]
            for channel, field in ledger.PROJECT_FIELDS.items():
                balance[field] -= accounting["measured"][channel]
        result = {"status": "closed" if close else "active", "registration_id": config["id"],
                  "registered_first_slots": result["registered_first_slots"], "first_states": result["first_states"],
                  "provider": accounting, "project_actual": result["project_actual"],
                  "physical": physical if config["evidence_class"] == "native" else None,
                  "fixture_execution": None if config["evidence_class"] == "native" or physical is None else {
                      "launches": physical["physical_launches"], "cost": physical["observed_cost"],
                  },
                  "close_reason": reason, "project_remaining": balance,
                  **({"unresolved": physical["unresolved_attempts"], "inflight": pending,
                      "outstanding_reservation": 0 if close else sum(
                          allocation["reserved_without_proof"] for allocation in physical["allocations"].values()),
                      "unspent_physical_allocation": result["registered_first_slots"] - physical["physical_launches"]}
                     if config["evidence_class"] == "native" and physical is not None else {})}
        if close:
            _save(archive, result)
            atomic_json(root / "budget.json", result)
        return result


def exercise(root, source_report):
    archive = FIXTURE_REFERENCE.resolve().parent
    evidence = read(source_report)
    if evidence["evidence_class"] != "synthetic":
        raise ValueError("The offline exercise expects the archived directional source fixture")
    rows = [row for row in evidence["rows"] if row["goal"] == INSPECTION and row["verified"]]
    projection = retainer_source.project_pairs(
        rows, margins={"opening_m": .004, "clearance_m": .005}, resolution={"opening_m": .004, "clearance_m": .005},
    )
    public_effects = {effect["provenance"]["run_id"]: effect for pair in projection["pairs"] for effect in pair["effects"]}
    licensed = [
        {"run_id": row["run_id"], "layout": row["seed"], "partition": row["partition"],
         "candidate": row["planned_u"], "success": row["success"], "source_workorder": INSPECTION,
         "source_license": "second-batch-source-qualification-fixture"}
        for row in rows
    ]
    summarized = [{**row, "public_effect": _public_effect(public_effects[row["run_id"]])} for row in licensed]
    reference = next(row for row in read(FIXTURE_REFERENCE)["rows"] if row["goal"] == LEFT and row["success"])
    requests = [
        workorder_request(WORKER_MODULE, public_workorder(LEFT), slot=slot, seed=60101,
                          condition="returning", partition=PARTITION, q="closed_entry", u="generated").to_dict()
        for slot in ("with-effects", "whole-program")
    ]
    programs = {name: (archive / "programs" / f"{name}.py").read_text(encoding="utf-8") for name in ("A", "B")}
    spec = {
        "id": "d1-same-worker-fixture-v1", "evidence_class": "synthetic", "requests": requests,
        "actor": {
            **read(open_actor.DEFAULT_CONFIG), "backend": provider.FIXTURE, "model": "same-worker-fixture-v1",
            "max_calls": 2, "max_model_input": 30_000, "max_model_output": 16_000, "max_output_bytes": 24_000,
            "provider": {"identity": "same-worker-fixture", "bounds": {"calls": 1, "input": 15_000, "output": 8000}},
        },
        "contexts": {name: {"version": name, "evidence_class": "synthetic", "rows": evidence_rows,
                            "default_candidate": candidate, "programs": programs}
                     for name, candidate, evidence_rows in (("effect-summary", "B", summarized),
                                                           ("whole-program-source", "A", licensed))},
        "context_by_slot": {"with-effects": "effect-summary", "whole-program": "whole-program-source"},
        "parent_library": {"version": "retainer-host-v4"},
        "references": {row["slot"]: {"receipt": reference["receipt"]} for row in requests},
    }
    prepare(root, spec)
    for request in requests:
        advance(root, request["slot"])
    result = report(root)
    _save(root / "report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--slot")
    parser.add_argument("--close", action="store_true")
    parser.add_argument("--reason")
    parser.add_argument("--source-report", type=Path, default=FIXTURE_SOURCE)
    parser.add_argument("action", nargs="?", choices=(
        "exercise", "preflight", "prepare", "approval-template", "authorize", "run", "report", "settle",
    ))
    args = parser.parse_args()
    if args.worker and args.output_root is not None:
        _worker(args.output_root.resolve())
        return
    if args.action is None:
        parser.error("Select an action")
    if args.action == "preflight":
        result = preflight(read(args.spec))
    else:
        root = args.archive.resolve()
        if args.action == "exercise":
            result = exercise(root, args.source_report)
        elif args.action == "prepare":
            result = prepare(root, read(args.spec))
        elif args.action == "approval-template":
            result = {**_authority(_config(root)), "approved_by": "", "approval_ref": ""}
        elif args.action == "authorize":
            result = authorize(root, args.approval)
        elif args.action == "run":
            result = advance(root, args.slot)
        elif args.action == "settle":
            result = settle(root, close=args.close, reason=args.reason)
        else:
            result = report(root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
