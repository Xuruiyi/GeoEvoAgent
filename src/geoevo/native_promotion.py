"""Review and load a native append for one retainer direction and condition."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from geoevo import (
    experiments,
    frozen_run,
    frozen_versions,
    native_successor,
    open_budget,
    retainer_qualification,
)
from geoevo import frozen_capability as consumer
from geoevo.alignment_study import freeze_json
from geoevo.m3_supplement import read
from geoevo.retainer_directional_policy import RIGHT, SCORING_VERSION, VERSION

KIND = "geoevo-native-retainer-append-v1"
ROUTES_KIND = "geoevo-native-retainer-routes-v1"
ENTRY = "closed-carrier"
DEFAULT_CANDIDATE = native_successor.REPO / "outputs/v3-batch4/retainer-development-3"
DEFAULT_VERSION = "retainer-directional-v1-right-retained-segmented-v4-B"


def _old_grid(selection_root=None):
    item = frozen_versions._legacy_capability(selection_root)
    loaded = consumer.load(item, selection_root=selection_root)
    grid = frozen_versions._legacy_grid(loaded, frozen_versions.DEFAULT_LEGACY)
    if not grid or any(not row["verified"] for row in grid.values()):
        raise ValueError("The original native parent grid must independently rescore")
    return item, grid


def _candidate(archive, *, goal, condition, action, version, selection_root=None):
    archive = archive.resolve()
    parent, grid = _old_grid(selection_root)
    config = read(archive / "registration.json")
    settlement = read(archive / "budget.json")
    open_budget.closed_project_balance(settlement)
    if (config["evidence_class"] != "native" or settlement["registration_id"] != config["id"]
            or config["task_version"] != VERSION or config["scoring_version"] != SCORING_VERSION):
        raise ValueError("Use a closed native candidate with the same normal worker and scorer")
    if config["kind"] == native_successor.KIND:
        _, support = native_successor.complete_support(archive, goal=goal, condition=condition, role=action)
        control = config["control"]
        contract = {"public_sampling": support[0]["sampling"], "candidate_support": "full_native_successor"}
    else:
        stage = retainer_qualification.read_frozen(archive, ["report", retainer_qualification.DEVELOPMENT])
        source = [row for row in stage["rows"] if row["assignment"]["condition"] == condition
                  and row["assignment"]["u"] == action]
        if len({row["assignment"]["seed"] for row in source}) < 2 or not all(
            row["verified"] and row["success"] and not row["constraint"] for row in source
        ):
            raise ValueError("Candidate needs two compliant original native source layouts in this condition")
        control = {key: config[key] for key in ("control_profile", "c_profile") if config.get(key)}
        support = [{key: row[key] for key in ("seed", "run_id", "receipt", "scoring_version")} for row in source]
        contract = {}
    program = archive / "programs" / f"{action}.py"
    order = native_successor.public_workorder(goal)
    tools = parent.required_tools
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "set_grippers"
           for node in ast.walk(ast.parse(program.read_bytes()))):
        tools = (*tools, "set_grippers")
    item = consumer.Capability(parent.task, goal, VERSION, version, order["successor"]["kind"], order["instruction"],
                               tools, native_successor.WORKER_MODULE, SCORING_VERSION,
                               parent.version, consumer.NATIVE_APPEND_SELECTION)
    if frozen_versions._domain(parent) == frozen_versions._domain(item):
        raise ValueError("An overlapping route requires a separately registered parent/child regression")
    return control, grid, {
        "kind": KIND, "scope": {"task": item.task, "goal": item.goal, "api": item.api,
                               "condition": condition, "entry": ENTRY},
        "parent": frozen_versions._serialized(parent), "candidate": frozen_versions._serialized(item),
        "candidate_archive": str(archive), "program_id": action, "program": str(program),
        "source_support": support,
        "old_cells": sorted(grid), "affected_old_cells": [],
        "old_regression": "recompute_original_router_and_scores", **contract,
    }


def design(parent, *, candidate=DEFAULT_CANDIDATE, layouts=native_successor.PROMOTION_LAYOUTS, excluded=(),
           goal=RIGHT, condition="retained", action="B", version=DEFAULT_VERSION, registration_id=None,
           workers=1, renderer_threads=2):
    control, _, promotion = _candidate(candidate, goal=goal, condition=condition, action=action, version=version)
    origin = read(candidate / "registration.json")
    if origin["kind"] == native_successor.KIND:
        if not version.strip() or version == DEFAULT_VERSION or not registration_id:
            raise ValueError("Register the new scoped candidate version and promotion identity")
        prior_layouts = {row["seed"] for row in origin["requests"]}
        prior_layouts.update((*native_successor.BATCH6_REFERENCE_LAYOUTS, *native_successor.BATCH6_TARGET_LAYOUTS))
    else:
        prior_layouts = set().union(*origin["layouts"].values())
    exclusions = set().union(excluded, native_successor.REFERENCE_LAYOUTS, native_successor.TARGET_LAYOUTS,
                             origin["formal_excluded_seeds"], prior_layouts)
    return {"parent": parent,
            "registration_id": registration_id or "v3-batch5-retainer-native-promotion-right-retained-B",
            "partition": native_successor.PROMOTION,
            "requests": [native_successor.request(goal, condition, seed, action, native_successor.PROMOTION,
                                                  side_view=promotion.get("public_sampling") is not None)
                         for seed in layouts],
            "control": control, "excluded": sorted(exclusions), "promotion": promotion,
            **({"workers": workers, "renderer_threads": renderer_threads} if origin["kind"] == native_successor.KIND else {})}


def verify_registration(config, *, selection_root=None):
    binding = config["promotion"]
    scope, candidate = binding["scope"], binding["candidate"]
    control, grid, expected = _candidate(Path(binding["candidate_archive"]), goal=scope["goal"],
                                         condition=scope["condition"], action=binding["program_id"],
                                         version=candidate["version"], selection_root=selection_root)
    if config["control"] != control or binding != expected or any(
        (row["goal"], row["condition"], row["u"], row["sampling"]) != (
            scope["goal"], scope["condition"], binding["program_id"], binding.get("public_sampling")
        )
        for row in config["requests"]
    ):
        raise ValueError("The promotion registration differs from the bound parent, candidate or narrow scope")
    if binding.get("candidate_support") == "full_native_successor":
        origin = read(Path(binding["candidate_archive"]) / "registration.json")
        prior = {row["seed"] for row in origin["requests"]}
        prior.update(row["seed"] for row in grid.values())
        if prior.intersection(row["seed"] for row in config["requests"]):
            raise ValueError("Promotion confirmation must use layouts independent of candidate support and the old grid")
    return grid


def verify_program(archive, binding):
    program = archive / "programs" / f"{binding['program_id']}.py"
    if program.read_bytes() != Path(binding["program"]).read_bytes():
        raise ValueError("Confirmation must use the original supported candidate program")


def review(archive, *, selection_root=None):
    archive = archive.resolve()
    config = read(archive / "registration.json")
    binding = config["promotion"]
    grid = verify_registration(config, selection_root=selection_root)
    verify_program(archive, binding)
    rows = native_successor.closed_rows(archive, native_successor.PROMOTION)
    decision = frozen_versions.evaluate_append(sorted(grid), grid, grid, rows)
    confirm_ids = {row["run_id"] for row in rows if row.get("run_id")}
    historical_ids = {row["run_id"] for row in (*grid.values(), *binding["source_support"])}
    if historical_ids & confirm_ids:
        raise ValueError("Promotion confirmation cannot reuse an original source or old-grid identity")
    return {**binding, **decision, "evidence_class": "native", "archive": str(archive),
            "active_version": binding["candidate" if decision["accepted"] else "parent"]["version"],
            "scoring_version": config["scoring_version"], "historical_native": frozen_versions._cost(list(grid.values()))}


def commit(version_root, archive, *, selection_root=None):
    decision = review(archive, selection_root=selection_root)
    path = version_root.resolve() / frozen_versions.DECISION
    parent = frozen_versions._restore_item(decision["parent"])
    grid = {row["request_id"]: row["parent"] for row in decision["old_regression"]}
    with TemporaryDirectory(prefix="geoevo-native-append-") as directory:
        staged = Path(directory)
        freeze_json(staged / frozen_versions.DECISION, decision)
        routed = consumer.lookup(*frozen_versions._domain(parent), version_root=staged, selection_root=selection_root)
        old = frozen_versions._legacy_grid(consumer.load(routed, version_root=staged, selection_root=selection_root),
                                          frozen_versions.DEFAULT_LEGACY)
    if routed != parent or old != grid:
        raise ValueError("The version decision changed an original route or old score")
    freeze_json(path, decision)
    return decision


def _routes(version_root):
    decision = read(version_root / frozen_versions.DECISION)
    if decision["kind"] == KIND:
        return [(version_root, decision)]
    if decision["kind"] != ROUTES_KIND:
        raise consumer.CapabilityError("Unknown native retainer route catalogue")
    entries = [(Path(path), read(Path(path) / frozen_versions.DECISION)) for path in decision["version_roots"]]
    _distinct_routes(entries)
    return entries


def _distinct_routes(entries):
    scopes, candidates = set(), set()
    if not entries:
        raise consumer.CapabilityError("The native route catalogue needs accepted route decisions")
    parent = entries[0][1]["parent"]
    for _, decision in entries:
        route = decision["scope"]
        scope = tuple(route[key] for key in ("task", "goal", "api", "condition"))
        candidate = decision["active_version"]
        if (decision["kind"] != KIND or not decision["accepted"] or decision["parent"] != parent
                or route["entry"] != ENTRY or scope in scopes or candidate in candidates):
            raise consumer.CapabilityError("The native route catalogue requires distinct accepted scopes and a shared parent")
        scopes.add(scope)
        candidates.add(candidate)


def combine(version_root, *scoped_roots):
    """Keep the accepted independently verified condition routes available through one consumer root."""
    entries = [(root.resolve(), read(root / frozen_versions.DECISION)) for root in scoped_roots]
    _distinct_routes(entries)
    decision = {"kind": ROUTES_KIND,
                "active_version": "+".join(row["active_version"] for _, row in entries),
                "version_roots": [str(root) for root, _ in entries]}
    freeze_json(version_root / frozen_versions.DECISION, decision)
    return decision


def lookup(version_root, task, goal, api, condition):
    for _, decision in _routes(version_root):
        scope = decision["scope"]
        if decision["accepted"] and (task, goal, api, condition) == tuple(
            scope[key] for key in ("task", "goal", "api", "condition")
        ):
            return frozen_versions._restore_item(decision["candidate"])
    return None


def load(item, version_root, *, selection_root=None):
    for root, decision in _routes(version_root):
        if decision["accepted"] and frozen_versions._restore_item(decision["candidate"]) == item:
            break
    else:
        raise consumer.CapabilityError("The native append is outside the accepted route catalogue")
    path = root / frozen_versions.DECISION
    archive = Path(decision["archive"])
    if review(archive, selection_root=selection_root) != decision:
        raise consumer.CapabilityError("The native append differs from its independent promotion decision")
    config = read(archive / "registration.json")
    original = decision["independent_source"][0]
    assignment = original["assignment"]
    program = archive / "programs" / f"{decision['program_id']}.py"
    return consumer.LoadedCapability(
        item, program.read_text(encoding="utf-8"), program,
        {"entry": ENTRY, "condition": decision["scope"]["condition"], "q": assignment["q"], "u": assignment["u"]},
        tuple(config["modules"]), read(archive / "runtime.json"),
        (str(path), *(row["receipt"] for row in decision["independent_source"])),
        Path(original["receipt"]).with_name("request.json"), assignment,
    )


def read_confirmation(loaded, output_root, request_id):
    """Rescore a native confirmation run without allocating a second launch."""
    decision = read(Path(loaded.evidence[0]))
    if output_root.resolve() != Path(decision["archive"]):
        raise consumer.CapabilityError("Use the original registered native confirmation archive")
    slot = request_id or loaded._assignment["slot"]
    rows = native_successor.closed_rows(output_root.resolve(), native_successor.PROMOTION)
    row = next((result for result in rows if result["assignment"]["slot"] == slot), None)
    if row is None:
        raise consumer.CapabilityError(f"No registered native confirmation slot {slot}")
    receipt = Path(row["receipt"])
    return {"slot": slot, "request_id": slot, "capability_version": loaded.capability.version,
            "state": "completed", "evidence_class": "native", "verified": row["verified"],
            "request": str(receipt.with_name("request.json")), "receipt_path": str(receipt), "receipt": read(receipt),
            "native_run": row["run"], "scoring_version": row["scoring_version"], "score": row["native_score"],
            "workorder_execution": row["workorder_execution"]}


def request(loaded, request_id, layout, condition, entry):
    if (condition, entry) != (loaded.route["condition"], loaded.route["entry"]):
        raise consumer.CapabilityError("This version requires its validated physical condition and closed entry")
    return experiments.ExperimentRequest.from_dict({**loaded._assignment, "slot": request_id, "seed": layout,
                                                    "partition": "frozen-deployment"})


def validate_request(loaded, assignment, entry):
    if assignment != request(loaded, assignment.slot, assignment.seed, assignment.condition, entry):
        raise consumer.CapabilityError("Registered request differs from the native version's exact scope")


def _call(loaded, program, data, lock_fd=None):
    archive = Path(read(Path(loaded.evidence[0]))["archive"])
    registration = read(archive / "registration.json")
    if (tuple(registration["modules"]) != loaded.dependencies
            or read(archive / "runtime.json") != loaded.runtime or native_successor._runtime() != loaded.runtime
            or loaded.source_path.read_text(encoding="utf-8") != loaded.source):
        raise consumer.CapabilityError("The installed runtime or frozen source differs from the approved native version")
    with frozen_run.snapshot_sources(native_successor.REPO, archive / "frozen-source", loaded.dependencies) as source:
        environment = native_successor._snapshot_environment(source)
        environment.pop("EGL_PLATFORM", None)
        environment.update(registration["backend_environment"])
        result = subprocess.run([sys.executable, "-P", "-c", program], input=json.dumps(data), env=environment,
                                text=True, capture_output=True, check=False,
                                pass_fds=(lock_fd,) if lock_fd is not None else ())
    if result.returncode:
        raise consumer.CapabilityError(result.stderr.strip() or result.stdout.strip())
    return json.loads(result.stdout)


def execute_request(loaded, assignment, output_dir, lock_fd):
    validate_request(loaded, assignment, loaded.route["entry"])
    case = output_dir / assignment.slot
    if not any((root / open_budget.CONFIG).is_file() and open_budget.registered(root, case)
               for root in (output_dir, *output_dir.parents)):
        raise consumer.CapabilityError("The native frozen version requires a registered and reserved host request")
    return _call(loaded, """
import json, sys
from pathlib import Path
from geoevo.experiments import ExperimentRequest, run
assignment, source, directory, worker = json.load(sys.stdin)
print(json.dumps(run(ExperimentRequest.from_dict(assignment), source, Path(directory), worker_module=worker)))
""", [assignment.to_dict(), loaded.source, str(output_dir), loaded.capability.worker], lock_fd)


def verify_result(loaded, receipt, raw):
    value = _call(loaded, """
import json, sys
from pathlib import Path
from geoevo.m3_supplement import read
from geoevo.retainer_directional_score import score
from geoevo.task_intake import verify_native_result
path, raw = json.load(sys.stdin)
verified = verify_native_result(Path(path), raw)
run = Path(verified['native_run'])
verified.update(score(run, read(run / 'pair.json'), raw))
print(json.dumps(verified))
""", [str(receipt), raw])
    if value["scoring_version"] != loaded.capability.scoring:
        raise consumer.CapabilityError("Receipt did not rescore under the native version's scorer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--version-root", type=Path)
    args = parser.parse_args()
    try:
        decision = commit(args.version_root, args.archive) if args.version_root else review(args.archive)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(decision, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
