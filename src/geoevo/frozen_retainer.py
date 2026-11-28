"""Task binding and native evidence for the frozen H3 retainer control."""

from __future__ import annotations

import ast
from dataclasses import asdict, replace
import json
from pathlib import Path
import runpy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from geoevo.experiments import ExperimentRequest
    from geoevo.frozen_capability import Capability, LoadedCapability

REPO = Path(__file__).resolve().parents[2]
H3 = REPO / "outputs/h3-retainer"
ARCHIVE = H3 / "confirmation"
DECISION = REPO / "outputs/retainer-capability-delivery/selection/retainer/decision.json"
KNOWN_SLOT = "38001-retained-empty-feedback-1"
ENTRY = "closed-carrier"
VERSION = "retainer-public-v4-empty-feedback"
SCORING = "retainer-host-v4"
SUCCESSOR = "unload_rebind_pick_place_release_clear"
TOOLS = ("get_task_context", "get_observation", "close_gripper", "move_to_joints", "open_gripper")
CONDITIONS = ("retained", "returning")
ROUTE = {"q": "empty", "u_low": "feedback", "u_high": None, "threshold": None}
CHOICES = {"indexed": "short_release", "feedback": "empty"}
PROGRAM = ARCHIVE / "frozen-source/empty-feedback.py"
SHORT_PROGRAM = ARCHIVE / "frozen-source/short_release-feedback.py"


def _read(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _freeze_json(path: Path, data: dict) -> None:
    from geoevo.m3_supplement import write_frozen

    write_frozen(path, (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode())


def _relative(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def _capability(task) -> dict:
    return {
        "task": "retainer",
        "goal": task.GOAL,
        "api": task.VERSION,
        "version": VERSION,
        "successor": SUCCESSOR,
        "language": task.TASK.language,
        "required_tools": list(TOOLS),
        "worker": task.WORKER_MODULE,
        "scoring": SCORING,
        "parent": None,
        "selection": "retainer",
    }


def rebuild(directory: Path) -> dict:
    """Freeze the choice using the source layout, before evaluating deployment."""
    from geoevo import h3_retainer, retainer_task
    from geoevo.m3_supplement import write_frozen

    source_script = H3 / "source-selection.py"
    source_selection = json.loads(json.dumps(runpy.run_path(str(source_script))["report"]()))
    archived = H3 / "source-selection.json"
    if (
        source_selection != _read(archived)
        or source_selection["selection"] != CHOICES
        or source_selection["verified_slots"] != 12
        or not source_selection["empty_feedback_equivalence"]["verified"]
        or source_selection["unresolved"]
    ):
        raise ValueError(f"Incomplete source-only retainer selection: {archived}")
    source = h3_retainer.source_for(CHOICES["feedback"], "feedback").encode()
    if source != PROGRAM.read_bytes():
        raise ValueError(f"Selected source differs from the archived deployment program: {PROGRAM}")
    write_frozen(directory / "program.py", source)
    config = _read(ARCHIVE / "registration.json")
    record = {
        "case": "H3 retainer",
        "active_version": VERSION,
        "accepted": True,
        "parent": None,
        "capability": _capability(retainer_task),
        "route": ROUTE,
        "provenance": "fixed_handwritten_feedback",
        "archive_program": _relative(PROGRAM),
        "known_request": _relative(ARCHIVE / KNOWN_SLOT / "request.json"),
        "runtime_archive": _relative(ARCHIVE),
        "runtime_registration": _relative(ARCHIVE / "registration.json"),
        "runtime_manifest": _relative(ARCHIVE / "runtime.json"),
        "source_reconstruction": _relative(source_script),
        "historical_source_selection": _relative(archived),
        "source_selection": source_selection,
        "deployment_verification": "confirmation.json",
        "applicability": {
            "entry": ENTRY, "conditions": list(CONDITIONS),
            "passive_settings": config["native_passive_settings"],
            "max_steps": retainer_task.MAX_STEPS, "timeout_s": retainer_task.TIMEOUT_S,
            "environment": retainer_task.TASK.environment,
            "camera": "agentview RGB-D in Panda base coordinates",
            "public_policy": retainer_task.PUBLIC_API,
            "host_success": config["criteria"]["complete_request"],
            "host_constraints": list(retainer_task.CONSTRAINTS),
            "source_scope": "35004 selection and eight historical deployment layouts",
        },
        "scorer": {
            "version": SCORING,
            "entry": "geoevo.retainer_task.make_adapter",
            "predicate": "geoevo.retainer_task.SlidingRetainerPickPlace._check_success",
            "frozen_source": _relative(ARCHIVE / "frozen-source/geoevo.retainer_task.py"),
            "provenance": _relative(H3 / "worker-provenance.json"),
        },
        "new_simulator_starts": 0,
        "new_model_submissions": 0,
    }
    _freeze_json(directory / "decision.json", record)
    return record


def _common_control_source(path: Path) -> list[str]:
    """Ignore the named Q and its implementation when comparing fixed U routes."""
    return [
        ast.dump(node) for node in ast.parse(path.read_bytes()).body
        if not (isinstance(node, ast.FunctionDef) and node.name == "q")
        and not (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id == "q_name")
    ]


def _evidence_index(historical: dict, record: dict) -> dict:
    groups = ("feedback_reselect", "feedback_carry")
    pairs = []
    for pair in historical["pairs"]:
        members = {}
        for group in groups:
            member = pair["members"][group]
            run = REPO / _relative(H3) / member["batch_relative_run"]
            slot = ARCHIVE / member["slot"]
            members[group] = {
                "slot": member["slot"], "q": member["actual_q"], "u": member["actual_u"],
                "run_id": member["native_run_id"], "run_dir": _relative(run),
                "receipt": _relative(slot / "receipt.json"),
                "request": _relative(slot / "request.json"),
                "program": _relative(run / "source/program.py"),
                "host_score": _relative(run / "pair.json"),
                "steps": member["steps"], "calls": member["calls"],
                "verified": member["verified"], "clean": member["clean"],
                "physical_constraints": member["physical_constraints"],
                "limit_hits": member["limit_hits"],
                "timing": member["timing"],
            }
        pairs.append({
            "layout": pair["seed"], "condition": pair["condition"], "members": members,
            "matched_entry": pair["new_u_pair_matched"], "saved_steps": pair["new_u_saved_steps"],
        })
    return {
        "case": record["case"], "active_version": record["active_version"], "route": record["route"],
        "evidence_grade": "historical_native",
        "source_decision": "decision.json",
        "historical_pair_report": _relative(H3 / "paired-results.json"),
        "historical_budget": _relative(H3 / "budget.json"),
        "deployment_denominator": len(pairs),
        "fixed_feedback_summary": {group: historical["group_summary"][group] for group in groups},
        "decision": historical["decision"]["disposition"],
        "mean_saved_steps": historical["decision"]["mean_saved_steps"],
        "saved_steps_range": historical["decision"]["saved_steps_range"],
        "conditions": historical["decision"]["conditions"],
        "layouts": historical["decision"]["layouts"],
        "pairs": pairs,
        "empty_reselection_and_always_empty": "identical_program_and_route",
        "new_simulator_starts": 0,
        "new_model_submissions": 0,
    }


def verify_confirmation(directory: Path) -> dict:
    """Audit historical deployment only after the source choice is frozen."""
    from geoevo import retainer_h3_analysis

    decision = _read(directory / "decision.json")
    if (
        decision["active_version"] != VERSION
        or decision["source_selection"]["selection"] != CHOICES
        or (directory / "program.py").read_bytes() != PROGRAM.read_bytes()
        or _common_control_source(PROGRAM) != _common_control_source(SHORT_PROGRAM)
    ):
        raise ValueError(f"Frozen retainer choice or fixed feedback source differs: {directory}")
    historical = retainer_h3_analysis.report(H3)
    if (
        historical != _read(H3 / "paired-results.json")
        or not historical["decision"]["new_u_both_routes_complete"]
        or not historical["decision"]["new_u_cost_passed"]
        or historical["decision"]["disposition"] != "cost_only_for_fixed_feedback"
    ):
        raise ValueError(f"Native fixed-feedback deployment did not match the archived report: {H3}")
    confirmation = _evidence_index(historical, decision)
    if not all(
        member["timing"]["feedback_rebind_matches_unloaded_cube"]
        and member["timing"]["native_final_clear"]
        for pair in confirmation["pairs"] for member in pair["members"].values()
    ):
        raise ValueError("Fixed feedback deployment is missing native rebind or clearance")
    _freeze_json(directory / "confirmation.json", confirmation)
    return confirmation


def resolve(decision_path: Path, item: Capability) -> Path:
    """Bind the selection product to the historically deployed source."""
    decision = _read(decision_path)
    registered = {**asdict(item), "required_tools": list(item.required_tools)}
    original = REPO / decision["known_request"]
    restored = decision_path.with_name("program.py")
    confirmation = decision_path.with_name("confirmation.json")
    if (
        decision["capability"] != registered or decision["active_version"] != item.version
        or decision["route"] != ROUTE or decision["accepted"] is not True
        or decision["archive_program"] != _relative(PROGRAM)
        or decision["runtime_archive"] != _relative(ARCHIVE)
        or decision["scorer"]["version"] != item.scoring
        or decision["scorer"]["frozen_source"] != _relative(
            ARCHIVE / "frozen-source/geoevo.retainer_task.py"
        )
        or decision["source_selection"] != _read(H3 / "source-selection.json")
        or original != ARCHIVE / KNOWN_SLOT / "request.json"
        or restored.read_bytes() != PROGRAM.read_bytes()
        or _read(confirmation) != _evidence_index(_read(H3 / "paired-results.json"), decision)
    ):
        raise ValueError(f"Retainer choice, deployed source or scoring evidence differs: {decision_path}")
    return PROGRAM


def restore(archive: Path, item: Capability, program: Path) -> tuple:
    """Restore the routed program and historical host assignment in the archived runtime."""
    from geoevo import evaluation, h3_retainer, m3_supplement, retainer_task

    config = _read(archive / "registration.json")
    expected = {**asdict(item), "required_tools": list(item.required_tools)}
    if _capability(retainer_task) != expected or config["choices"] != CHOICES:
        raise ValueError(f"Frozen worker and public binding differ: {archive}")
    source = h3_retainer.source_for(CHOICES["feedback"], "feedback")
    if source.encode() != program.read_bytes():
        raise ValueError(f"Frozen retainer compiler produced different bytes: {program}")
    runtime = _read(archive / "runtime.json")
    if runtime != evaluation._runtime():
        raise ValueError(f"Installed runtime differs from retainer deployment: {archive / 'runtime.json'}")
    requests = m3_supplement.planned_requests(
        config, config["active_stage"], goal=retainer_task.GOAL, version=retainer_task.VERSION,
    )
    if [asdict(request) for request in requests] != _read(archive / "schedule.json"):
        raise ValueError(f"Retainer host schedule differs: {archive / 'schedule.json'}")
    selected = [request for request in requests if request.u == program.stem]
    if len(selected) != 16:
        raise ValueError(f"Incomplete fixed feedback deployment schedule: {archive}")
    original = archive / KNOWN_SLOT / "request.json"
    request = next(request for request in selected if request.slot == KNOWN_SLOT)
    meta = {
        "route": ROUTE, "dependencies": config["freeze_modules"], "runtime": runtime,
        "evidence": [str(archive / request.slot / "receipt.json") for request in selected],
    }
    return request, source, original, meta, None


def request(
    loaded: LoadedCapability, request_id: str, layout: int, condition: str, entry: str,
) -> ExperimentRequest:
    """Build the host assignment for a closed carrier on a registered layout."""
    from geoevo.experiments import ExperimentRequest

    if entry != ENTRY:
        raise ValueError(f"retainer: incompatible entry {entry!r}; expected {ENTRY!r}")
    if type(layout) is not int or layout < 1000:
        raise ValueError(f"retainer: incompatible layout {layout!r}; expected an integer seed >= 1000")
    if condition not in CONDITIONS:
        raise ValueError(f"retainer: incompatible condition {condition!r}; expected one of {CONDITIONS}")
    original = ExperimentRequest(**loaded._assignment)
    return replace(
        original, slot=request_id, seed=layout, condition=condition,
        partition="retainer-capability-engineering",
        sampling={"design": "registered_frozen_capability", "p_q": None, "p_u": None},
    )


def validate_request(loaded: LoadedCapability, native: ExperimentRequest, entry: str) -> None:
    expected = request(loaded, native.slot, native.seed, native.condition, entry)
    actual_fields = asdict(native)
    for field, value in asdict(expected).items():
        if actual_fields[field] != value:
            raise ValueError(f"retainer {native.slot}: incompatible {field} {actual_fields[field]!r}; expected {value!r}")


def verify_result(receipt_path: Path, row: dict) -> dict:
    """Read the v4 host score with its executed feedback and release milestones."""
    from geoevo import retainer_h3_analysis, retainer_report
    from geoevo.task_intake import verify_native_result

    result = verify_native_result(receipt_path, row)
    run = Path(result["native_run"])
    pair = _read(Path(result["host_evaluation_file"]))
    score = result["host_score"]
    item = {
        "receipt": row, "verified": (run / "episode/reset.json").is_file(),
        "host": score, "public_diagnostics": pair["public_policy_diagnostics"],
        "public_samples": pair["public_samples"],
    }
    fixture = _read(ARCHIVE / "registration.json")["native_passive_settings"]
    case = retainer_report._case(receipt_path.parent.parent, item, fixture)
    if not case["verified"]:
        raise ValueError(f"Retainer v4 score disagrees with the native trajectory: {receipt_path}")
    if (
        (row["q_started"] and row["actual_q"] != "empty")
        or (row["u_started"] and row["actual_u"] != "feedback")
    ):
        raise ValueError(f"Actual retainer route differs from the frozen program: {receipt_path}")
    timing = retainer_h3_analysis.timing(run, item, case)
    lift = timing["native_lift_step"]
    release = next((
        event["step"] for event in timing["gripper_events"]
        if event["name"] == "open_gripper" and event["ok"] and lift is not None and event["step"] >= lift
    ), None)
    clear = timing["waypoint_end_steps"].get("place_clear") if case["hand_clear"] else None
    if case["clean"] and (
        not timing["feedback_rebind_matches_unloaded_cube"]
        or release is None or clear is None or release > clear
        or not score["final"]["payload_on_pad"] or score["final"]["payload_grasped"]
    ):
        raise ValueError(f"Successful retainer score is missing rebind, release or clearance: {receipt_path}")
    return {
        **result,
        "retainer_evidence": {
            **case, "timing": timing, "release_step": release, "clear_step": clear,
        },
    }
