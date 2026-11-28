"""Consume the two original dual-stiffness ordinary button controls."""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from dataclasses import asdict
from inspect import getsource
import json
import os
from pathlib import Path
import subprocess
import sys

from geoevo import button_qualification as qualification
from geoevo import frozen_capability as consumer
from geoevo import frozen_request, frozen_run, open_budget
from geoevo.decision_window_b3 import _jsonl
from geoevo.m3_supplement import read, write_frozen
from geoevo.open_pilot import _stage_lock

ARCHIVE = consumer.REPO / "outputs/v3-batch6/button-qualification"
REGISTRATION_ID = "v3-batch6-button-independent-hand-segmented-v2"
API = consumer.BOUNDED_BUTTON_API
SELECTION = consumer.BOUNDED_BUTTON_SELECTION
ENTRY = "closed-rail"
LONG = "button-public-stop-v3-long"
ORDINARY_C = "button-public-stop-v3-C"
PROGRAMS = {LONG: "long", ORDINARY_C: "C"}
APPROVAL = "button-deployment-approval.json"


def lookup(version: str | None, condition: str | None) -> consumer.Capability:
    if condition is not None and condition not in qualification.scoring.STIFFNESS:
        raise consumer.CapabilityError(f"Unsupported bounded button condition {condition!r}")
    version = LONG if version is None else version
    if version not in PROGRAMS:
        raise consumer.CapabilityError(f"Unknown bounded button version {version!r}")
    return consumer.Capability(
        "slider-button", qualification.GOAL, API, version, "press_button_release_and_clear",
        qualification.TASK.language, consumer.TOOLS, qualification.WORKER,
        qualification.scoring.VERSION, None, SELECTION,
    )


@contextmanager
def _snapshot_environment(root, config, modules):
    with frozen_run.snapshot_sources(
        consumer.REPO, root / "frozen-source", modules, qualified_filenames=False,
    ) as snapshot:
        environment = os.environ.copy()
        environment.pop("EGL_PLATFORM", None)
        environment.update(config["backend_environment"])
        environment.update(PYTHONDONTWRITEBYTECODE="1",
                           PYTHONPATH=os.pathsep.join((str(snapshot), str(consumer.REPO / "src"))))
        yield environment


def _call(arguments, environment, *, payload=None, lock_fd=None):
    process = subprocess.run(
        [sys.executable, "-P", *arguments], cwd=consumer.REPO, env=environment,
        input=payload, capture_output=True, text=True, check=False,
        pass_fds=(lock_fd,) if lock_fd is not None else (),
    )
    if process.returncode:
        raise consumer.CapabilityError(process.stderr.strip() or process.stdout.strip())
    return json.loads(process.stdout)


def read_archive(root: Path, config: dict, modules: tuple[str, ...]) -> dict:
    """Recompute the panel in an independent process from the recorded source bytes."""
    with _snapshot_environment(root, config, modules) as environment:
        return _call(["-m", qualification.WORKER, "--archive", str(root), "report"], environment)


def _closed_panel(root: Path) -> tuple[dict, tuple[str, ...], dict]:
    config = read(root / "registration.json")
    settlement = read(root / "budget.json")
    open_budget.closed_project_balance(settlement)
    if (
        (config["id"], config["task"], config["goal"], config["worker"], config["scoring"], config["slot_limits"])
        != (REGISTRATION_ID, API, qualification.GOAL, qualification.WORKER,
            qualification.scoring.VERSION, qualification.SLOT_LIMITS)
        or config["runtime"] != qualification._runtime()
    ):
        raise consumer.CapabilityError("The bounded button deployment differs from its original registration or runtime")
    modules = tuple(f"geoevo.{Path(name).stem}" for name in qualification._frozen_modules(config))
    state = read_archive(root, config, modules)
    if (
        any(state[key] != settlement[key] for key in (
            "registration_id", "evidence_class", "registered", "native_runs", "real_usage", "states",
        ))
        or state["states"]["inflight"] or state["states"]["unresolved"]
        or state["decisions"]["development"]["champion"] != "long"
        or state["decisions"]["confirmation"]["status"] != "ordinary_coverage"
        or state["decisions"]["confirmation"]["learning_admitted"]
        or set(state["decisions"]["confirmation"]["covering_programs"]) != set(PROGRAMS.values())
    ):
        raise consumer.CapabilityError("The original button decision or closure differs from its native records")
    return config, modules, state


def _support(config: dict, state: dict, program: str) -> dict:
    cells = [row for row in state["stages"]["confirmation"]["rows"] if row["program"] == program]
    layouts = config["layouts"]["confirmation"]
    expected = {(seed, condition) for seed in layouts for condition in config["stiffness"]}
    if (len(layouts) != 2 or len(cells) != 4 or len({row["run_id"] for row in cells}) != 4
            or {(row["seed"], row["condition"]) for row in cells} != expected
            or not all(row["status"] == "compliant" and row["score"]["success"] for row in cells)):
        raise consumer.CapabilityError(f"Button {program} lacks its four original compliant independent confirmations")
    return {row["slot"]: row for row in cells}


def _load(
    item: consumer.Capability, root: Path, config: dict, modules: tuple[str, ...], state: dict,
) -> consumer.LoadedCapability:
    program = PROGRAMS[item.version]
    support = _support(config, state, program)
    choice = next(iter(support.values()))
    source = root / "programs" / f"{program}.py"
    calibration = state["decisions"]["calibration"]
    route = {
        "entry": ENTRY, "conditions_n_per_m": config["stiffness"], "q": choice["assignment"]["q"], "u": program,
        "task_version": config["task"], "slot_limits": config["slot_limits"],
        "estimator": config["estimator"], "e_m": calibration["e_m"], "b_m": calibration["b_m"],
        "role": "ordinary_champion" if item.version == LONG else "independently_confirmed_ordinary_C",
        "fallback": "explicit_C_before_a_separately_authorized_request" if item.version == LONG else None,
    }
    evidence = (str(root / "confirmation/decision.json"), *(str(root / row["receipt"]) for row in support.values()))
    return consumer.LoadedCapability(
        item, source.read_text(encoding="utf-8"), source, route, modules, config["runtime"], evidence,
        (root / choice["receipt"]).with_name("request.json"), choice["assignment"], support,
    )


def load(item: consumer.Capability) -> consumer.LoadedCapability:
    if item != lookup(item.version, None):
        raise consumer.CapabilityError(f"Unexpected bounded button binding for {item.version}")
    return _load(item, ARCHIVE, *_closed_panel(ARCHIVE))


def read_result(loaded: consumer.LoadedCapability, output_root: Path, request_id: str | None) -> dict:
    if output_root.resolve() not in (ARCHIVE, ARCHIVE / "confirmation"):
        raise consumer.CapabilityError("Use the original bounded button qualification or confirmation directory")
    slot = request_id or loaded._assignment["slot"]
    support = loaded._native_evidence or {}
    if slot not in support:
        raise consumer.CapabilityError(f"No original confirmation for {loaded.capability.version}/{slot}")
    selected = support[slot]
    receipt_path = ARCHIVE / selected["receipt"]
    request_path = receipt_path.with_name("request.json")
    receipt = read(receipt_path)
    if (
        read(request_path) != selected["assignment"]
        or any(receipt.get(key) != value for key, value in selected["assignment"].items())
        or receipt["run_id"] != selected["run_id"]
        or receipt["worker_module"] != loaded.capability.worker
        or receipt_path.with_name("program.py").read_bytes() != loaded.source.encode("utf-8")
    ):
        raise consumer.CapabilityError(f"Original bounded button request or receipt differs: {slot}")
    return {
        "version": receipt["version"], "capability_version": loaded.capability.version,
        "scoring_version": loaded.capability.scoring, "entry": ENTRY, "state": receipt["status"],
        "evidence_class": "native", "verified": True, "slot": slot, "request_id": slot,
        "request": str(request_path), "receipt_path": str(receipt_path), "receipt": receipt,
        "native_run": str(ARCHIVE / selected["run"]), "score": selected["score"], "timing": selected["timing"],
    }


def _assignment(item, request_id, layout, condition, entry):
    if type(layout) is not int or entry != ENTRY or condition not in qualification.scoring.STIFFNESS:
        raise consumer.CapabilityError("The bounded button requires a layout, closed rail, and validated stiffness")
    return qualification.experiments.ExperimentRequest(
        request_id, seed=layout, partition="frozen-deployment", condition=condition,
        goal=item.goal, q="nudge", u=PROGRAMS[item.version], version=API, **qualification.SLOT_LIMITS,
    )


def request(loaded, request_id, layout, condition, entry):
    return _assignment(loaded.capability, request_id, layout, condition, entry)


def validate_request(loaded, assignment, entry):
    if assignment != request(loaded, assignment.slot, assignment.seed, assignment.condition, entry):
        raise consumer.CapabilityError("Assignment differs from the frozen bounded button scope")


def approval_template(root: Path) -> dict:
    root = root.resolve()
    registration = read(root / frozen_request.REGISTRATION)
    budget = read(root / open_budget.CONFIG)
    original = read(ARCHIVE / "registration.json")
    count = registration["denominator"]
    parent = Path(budget["parent_settlement"]).resolve()
    if (count != len(registration["requests"]) or not 0 < count <= budget["physical_allocation"]["registered"]
            or budget["backend_environment"] != original["backend_environment"]
            or open_budget.closed_project_balance(read(parent)) != budget["project_remaining_at_start"]):
        raise consumer.CapabilityError("Use a bounded button registration with its closed parent and plant runtime")
    return {
        "kind": "geoevo-bounded-button-deployment-approval-v1", "budget": budget,
        "registration": str(root / frozen_request.REGISTRATION), "requests": registration,
        "parent_settlement": str(parent), "source_registration": original["id"],
        "runtime": original["runtime"], "slot_limits": qualification.SLOT_LIMITS,
        "limits": {"physical_launches": count, "control_steps": count * qualification.SLOT_LIMITS["max_steps"],
                   "worker_seconds": count * qualification.SLOT_LIMITS["timeout_s"]},
    }


def _verify_approval(root, approval):
    if (any(approval.get(key) != value for key, value in approval_template(root).items()) or not all(
        isinstance(approval.get(key), str) and approval[key].strip() for key in ("approved_by", "approval_ref")
    )):
        raise consumer.CapabilityError("The bounded button approval must bind the registered requests and limits")


def authorize(root: Path, path: Path) -> dict:
    approval = read(path)
    with _stage_lock(root):
        open_budget.require_open(root)
        _verify_approval(root, approval)
        write_frozen(root / APPROVAL, (json.dumps(approval, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return approval


def require_approval(root):
    path = root / APPROVAL
    if not path.is_file():
        raise consumer.CapabilityError("The bounded button needs a separately bound deployment approval")
    approval = read(path)
    _verify_approval(root, approval)
    return approval


def worker_assignment(root: Path, case: Path):
    approval = require_approval(root)
    binding = approval["requests"]["requests"][case.name]
    fields = binding["capability"]
    item = lookup(fields["version"], None)
    expected = {**asdict(item), "required_tools": list(item.required_tools)}
    assignment = read(case / "request.json")
    request = _assignment(item, case.name, assignment["seed"], assignment["condition"], binding["entry"])
    program = ARCHIVE / "programs" / f"{request.u}.py"
    if (
        approval["budget"].get("test_only") or not open_budget.registered(root, case)
        or binding["allocation"] != "registered" or binding["scoring"] != item.scoring or fields != expected
        or consumer.REPO / binding["selection"] != ARCHIVE / "confirmation/decision.json"
        or consumer.REPO / binding["program"] != program or binding["assignment"] != assignment
        or request.to_dict() != assignment or (case / "program.py").read_bytes() != program.read_bytes()
    ):
        raise consumer.CapabilityError("The button worker requires the approved, admitted frozen request")
    return request


def verify_worker_source():
    original = ast.parse((ARCHIVE / "frozen-source/button_qualification.py").read_text(encoding="utf-8"))
    worker = next(node for node in original.body if isinstance(node, ast.FunctionDef) and node.name == "_worker")
    start = next(index for index, node in enumerate(worker.body)
                 if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "evidence"
                                                        for target in node.targets))
    current = ast.parse(getsource(qualification))
    live = next(node for node in current.body if isinstance(node, ast.FunctionDef)
                and node.name == "_execute_bound_episode")

    def task_bindings(module):
        return [ast.dump(node) for node in module.body if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id in {"GOAL", "TASK", "STOP_VERSION"}
                        for target in node.targets)]

    if (ast.dump(ast.Module(body=worker.body[start:]), include_attributes=False)
            != ast.dump(ast.Module(body=live.body), include_attributes=False)
            or task_bindings(original) != task_bindings(current)):
        raise consumer.CapabilityError("The normal button worker body differs from the native execution reference")


def execute_request(loaded, assignment, output_dir, lock_fd):
    validate_request(loaded, assignment, ENTRY)
    verify_worker_source()
    config = read(ARCHIVE / "registration.json")
    modules = tuple(f"geoevo.{Path(name).stem}" for name in qualification._frozen_modules(config))
    if (config["runtime"] != qualification._runtime() or config["runtime"] != loaded.runtime
            or modules != loaded.dependencies
            or loaded.source.encode("utf-8") != (ARCHIVE / "programs" / f"{assignment.u}.py").read_bytes()):
        raise consumer.CapabilityError("The installed button execution runtime differs from the frozen registration")
    modules = tuple(module for module in loaded.dependencies if module != qualification.WORKER)
    with _snapshot_environment(ARCHIVE, config, modules) as environment:
        return _call(["-c", """
import json, sys
from pathlib import Path
from geoevo.experiments import ExperimentRequest, run
assignment, source, directory, worker = json.load(sys.stdin)
print(json.dumps(run(ExperimentRequest.from_dict(assignment), source, Path(directory), worker_module=worker)))
"""], environment, payload=json.dumps([
            assignment.to_dict(), loaded.source, str(output_dir), loaded.capability.worker,
        ]), lock_fd=lock_fd)


def _rescore(receipt, raw, config):
    from geoevo.task_intake import verify_native_result

    checked = verify_native_result(receipt, raw)
    run = Path(checked["native_run"])
    pair = read(run / "pair.json")
    evaluation = pair["host_evaluation"]
    recorded = evaluation["score"]
    controls = _jsonl(run / qualification.TRACE)
    score = qualification.scoring.score(
        read(run / qualification.NATIVE), controls, raw["steps_executed"],
        {**evaluation, "endpoint_success": recorded["old_endpoint_success"]},
        condition=raw["condition"], button_position=qualification.m3_task.button_position(raw["seed"]),
    )
    if score != recorded:
        raise consumer.CapabilityError("The bounded button score differs from the original integrated scorer")
    estimator = config["estimator"]
    timing = qualification.scoring.timing(
        run, pair, controls, stop_estimator=estimator,
        retains_side_reference=estimator in config["calibration"].get("estimators_retaining_side_reference", ()),
    )
    return {**checked, "verified": True, "evidence_class": "native", "score": score, "timing": timing}


def verify_result(loaded, receipt, raw):
    config = read(ARCHIVE / "registration.json")
    with _snapshot_environment(ARCHIVE, config, loaded.dependencies) as environment:
        return _call(["-c", """
import json, sys
from pathlib import Path
from geoevo.frozen_button import _rescore
receipt, raw, config = json.load(sys.stdin)
print(json.dumps(_rescore(Path(receipt), raw, config)))
"""], environment, payload=json.dumps([str(receipt), raw, config]))


def _summary():
    """Read both ordinary controls and each original confirmation once."""
    config, modules, state = _closed_panel(ARCHIVE)
    verify_worker_source()
    capabilities = {}
    for version in PROGRAMS:
        item = consumer.lookup("slider-button", config["goal"], API, version=version)
        loaded = _load(item, ARCHIVE, config, modules, state)
        capabilities[version] = {
            "capability": asdict(item), "route": loaded.route, "source": str(loaded.source_path),
            "registered": 4, "compliant": 4,
            "confirmations": [consumer.read_result(loaded, ARCHIVE, request_id=slot)
                              for slot in loaded._native_evidence],
        }
    print(json.dumps({
        "registration_id": REGISTRATION_ID, "readback": capabilities,
        "development": state["decisions"]["development"], "deployment_worker_matches_original": True,
        "new_native_launches": 0,
    }, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("readback", "approval-template", "authorize"), default="readback")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--approval", type=Path)
    args = parser.parse_args()
    if args.action == "readback":
        _summary()
        return
    if args.output_root is None or (args.action == "authorize" and args.approval is None):
        parser.error("Approval operations need --output-root, and authorize needs --approval")
    try:
        result = (approval_template(args.output_root) if args.action == "approval-template"
                  else authorize(args.output_root, args.approval))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
