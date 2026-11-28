"""Offline D1 first generation and separately granted D2 target attempts."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
from time import monotonic

from cap_harness.artifacts import atomic_json
from cap_harness.registry import ROBOSUITE_PUBLIC_TOOL_NAMES
from cap_harness.runtime import _ProgramValidator
from geoevo import experiments, open_actor, open_budget
from geoevo import open_actor_provider as provider
from geoevo.comparison_evidence import endpoint
from geoevo.frozen_request import _reconcile
from geoevo.m3_supplement import read
from geoevo.open_pilot import _stage_lock
from geoevo.retainer_directional import WORKER_MODULE, execute, public_workorder
from geoevo.retainer_directional_fixture import FixtureAdapter
from geoevo.retainer_directional_policy import INSPECTION, LEFT, SCORING_VERSION
from geoevo.retainer_directional_score import score
from geoevo.robosuite_bridge import read_public_sample
from geoevo.task_intake import verify_native_result, workorder_request

KIND = "geoevo-first-program-fixture-v1"
WORKER = "geoevo.first_program"
PARTITION = "first-program-fixture"
RETRY_SUFFIX = "--d2-"


def _now():
    return datetime.now(timezone.utc).isoformat()


def _save(path, value):
    _save_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def _save_text(path, value):
    if path.is_file():
        if path.read_text(encoding="utf-8") != value:
            raise ValueError(f"Frozen content differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(value, encoding="utf-8")
        temporary.replace(path)


def register(root, requests, actor, source_experience):
    """Register fixture identities, source-only public experience and generation limits."""
    assignments = {request.slot: request.to_dict() for request in requests}
    open_actor.validate_config(actor, slots=len(assignments))
    if (
        actor["backend"] != provider.FIXTURE or actor["provider"]["bounds"]["calls"] != 1
        or "batch_ledger" in actor or len(assignments) != len(requests)
        or any(
            request.partition != PARTITION or request.workorder != public_workorder(request.goal)
            or RETRY_SUFFIX in request.slot
            or not request.slot.replace("-", "").replace("_", "").isascii()
            or not request.slot.replace("-", "").replace("_", "").isalnum()
            for request in requests
        )
    ):
        raise ValueError("D1 requires distinct fixture requests and a single-entry offline provider")
    with _stage_lock(root):
        _save(root / "registration.json", {
            "kind": KIND, "evidence_class": "synthetic", "physical_authority": 0,
            "worker": WORKER, "scoring_version": SCORING_VERSION,
            "actor": actor, "requests": assignments, "source_experience": source_experience,
            "public_api": sorted(ROBOSUITE_PUBLIC_TOOL_NAMES),
        })


def _registration(root):
    config = read(root / "registration.json")
    if (
        config["kind"] != KIND or config["evidence_class"] != "synthetic"
        or config["physical_authority"] != 0 or config["worker"] != WORKER
        or config["scoring_version"] != SCORING_VERSION
        or config["public_api"] != sorted(ROBOSUITE_PUBLIC_TOOL_NAMES)
        or config["actor"]["backend"] != provider.FIXTURE
        or config["actor"]["provider"]["bounds"]["calls"] != 1
    ):
        raise ValueError("Only the registered zero-physics fixture is admitted")
    return config


def _attempt_dir(root, slot):
    return root / "attempts" / slot


def _permission(root, request_id):
    path = root / "d2" / request_id / "permission.json"
    return read(path) if path.is_file() else {"feedback_writes": False, "retries": 0}


def register_d2(root, request_id, *, permission_id, feedback_writes, retries):
    """Grant target-feedback writes and an independent cap on extra attempts."""
    config = _registration(root)
    if (
        request_id not in config["requests"] or not permission_id
        or type(feedback_writes) is not bool or type(retries) is not int or retries < 0
    ):
        raise ValueError("Grant D2 only for a registered request with explicit write and retry limits")
    with _stage_lock(root):
        previous = _permission(root, request_id)
        if not previous.get("permission_id"):
            registered = sum(
                _permission(root, key)["retries"] for key in config["requests"]
            )
            if len(config["requests"]) + registered + retries > config["actor"]["max_calls"]:
                raise ValueError("D2 retries exceed the registered fixture provider slots")
        _save(root / "d2" / request_id / "permission.json", {
            "request_id": request_id, "permission_id": permission_id,
            "feedback_writes": feedback_writes, "retries": retries, "evidence_class": "synthetic",
        })


def _initial_observation(request):
    class ObservationRecorder:
        def on_reset(self, observation, metadata):
            pass

    adapter = FixtureAdapter(ObservationRecorder(), condition=request.condition,
                             goal=request.goal, public_workorder=request.workorder)
    try:
        return read_public_sample(adapter.reset(None, request.seed))
    finally:
        adapter.close()


def _slot(request_id, number):
    return request_id if not number else f"{request_id}{RETRY_SUFFIX}{number}"


def _freeze_context(root, config, request_id, number, grant, request):
    directory = _attempt_dir(root, request.slot)
    previous_feedback = root / "d2" / request_id / f"feedback-{number - 1}.json"
    if number and grant["feedback_writes"] and not previous_feedback.is_file():
        raise ValueError("Record the authorized public target feedback before the D2 attempt")
    feedback = read(previous_feedback)["public"] if number and grant["feedback_writes"] else None
    context = {
        "mode": "D2" if number else "D1",
        "evidence_class": "synthetic", "public_workorder": request.workorder,
        "initial_observation": _initial_observation(request),
        "source_experience": config["source_experience"],
        "public_api": config["public_api"],
        "control_step_limit": request.max_steps,
        "instruction": "Return one complete CaP program using the frozen public task and tools.",
    }
    if feedback is not None:
        context["target_feedback"] = feedback
    _save(directory / "assignment.json", {
        "request": request.to_dict(), "request_id": request_id, "attempt": number,
        "permission_id": grant.get("permission_id") if number else None,
    })
    _save(directory / "context.json", context)
    return context


def _recover_run(case, request, *, worker=WORKER):
    run = _attempt_run(case)
    if run and (run / "run.json").is_file():
        _reconcile(case, run, request, worker, verify_native_result)


def _attempt_run(case):
    runs = sorted(case.glob("*/run-*"))
    if len(runs) > 1:
        raise ValueError(f"Multiple native runs occupy one attempt: {case}")
    return runs[0] if runs else None


def _compile(directory, source):
    path = directory / "compilation.json"
    if path.is_file():
        return read(path)
    start = monotonic()
    error = None
    try:
        tree = ast.parse(source, filename="generated.py")
        _ProgramValidator().visit(tree)
        compile(tree, "generated.py", "exec")
    except (SyntaxError, ValueError) as exc:
        error = str(exc)
    result = {"status": "failed" if error else "compiled", "error": error,
              "wall_s": round(monotonic() - start, 6), "completed_at": _now()}
    _save(path, result)
    return result


def _advance(root, config, request, request_id, number, grant, send):
    directory = _attempt_dir(root, request.slot)
    if (directory / "context.json").is_file():
        context = read(directory / "context.json")
    else:
        context = _freeze_context(root, config, request_id, number, grant, request)
    actor_slot = open_actor.register(
        root, request.slot, json.dumps(context, ensure_ascii=False, sort_keys=True),
        block=request.slot, arm="D2" if number else "D1", kind="complete_program",
    )
    dispatch = actor_slot / "dispatch.json"
    actor_receipt = actor_slot / "receipt.json"
    if not dispatch.is_file():
        open_actor.dispatch_ready(root, workers=1, blocks=[request.slot], fixture_transport=send)
    elif not actor_receipt.is_file() or read(actor_receipt)["billable_upper"] is not None:
        open_actor.reconcile(root, request.slot, fixture_transport=send)
    if not actor_receipt.is_file():
        return _result(root, request.slot)
    generation = read(actor_receipt)
    if generation["status"] != "completed":
        return _result(root, request.slot)
    source = open_actor.source(actor_slot)
    if source is None:
        raise ValueError("Completed generation lacks a usable source receipt")
    compilation = _compile(directory, source)
    if compilation["status"] == "failed":
        return _result(root, request.slot)
    _save_text(directory / "program.py", source)
    if not (directory / "frozen.json").is_file():
        _save(directory / "frozen.json", {
            "fixture_submission": generation["dispatch"], "frozen_at": _now(),
            "source": "program.py", "context": "context.json",
        })
    execution = root / "execution"
    case = execution / request.slot
    if not case.exists():
        experiments.run(request, source, execution, worker_module=WORKER)
    elif not (case / "receipt.json").is_file():
        _recover_run(case, request)
    return _result(root, request.slot)


def advance(root, request_id, send, *, retry=0):
    """Submit or look up one attempt, then execute the validated frozen program."""
    with _stage_lock(root):
        config = _registration(root)
        request = experiments.ExperimentRequest.from_dict(config["requests"][request_id])
        grant = _permission(root, request_id)
        if type(retry) is not int or not 0 <= retry <= grant["retries"]:
            raise ValueError("D2 retry is outside the independently registered limit")
        if retry:
            previous = _result(root, _slot(request_id, retry - 1))
            if previous["state"] not in {"success", "execution_failure", "generation_failure",
                                         "compilation_failure"}:
                raise ValueError("D2 needs the previous attempt's verified terminal")
            request = replace(request, slot=_slot(request_id, retry), repeat=retry + 1)
        return _advance(root, config, request, request_id, retry, grant, send)


class _BoundFixture(FixtureAdapter):
    def __init__(self, recorder, *, directory, case, **kwargs):
        super().__init__(recorder, **kwargs)
        self.directory = directory
        self.case = case

    def reset(self, task_ref, seed):
        reset = super().reset(task_ref, seed)
        frozen = read(self.directory / "frozen.json")
        context = read(self.directory / "context.json")
        observation = read_public_sample(reset)
        if (
            observation != context["initial_observation"]
            or self.order != context["public_workorder"]
            or self.recorder.step_count != 0
            or (self.case / "program.py").read_bytes()
            != (self.directory / frozen["source"]).read_bytes()
        ):
            raise ValueError("Working reset or program differs from the frozen D1/D2 context")
        atomic_json(self.case / "first-command-gate.json", {
            "run_id": self.recorder.run_id, "step": self.recorder.step_count,
            "checked_at": _now(), "frozen_at": frozen["frozen_at"],
            "initial_observation": observation,
        })
        return reset


def _worker(case):
    root = case.parent.parent
    _registration(root)
    directory = _attempt_dir(root, case.name)
    assignment = read(case / "request.json")
    if assignment != read(directory / "assignment.json")["request"]:
        raise ValueError("The worker request differs from the registered D1/D2 attempt")
    execute(experiments.ExperimentRequest.from_dict(assignment), case,
            adapter_factory=partial(_BoundFixture, directory=directory, case=case))


def _native(root, slot, *, evidence_class="synthetic"):
    directory = _attempt_dir(root, slot)
    case = root / "execution" / slot
    record = endpoint(case / "receipt.json", assignment=read(directory / "assignment.json")["request"],
                      program=directory / "program.py", score=score, evidence_class=evidence_class)
    if not record["verified"]:
        return record
    native_program = Path(record["program"])
    gate = read(case / "first-command-gate.json")
    frozen = read(directory / "frozen.json")
    with (Path(record["run"]) / "trace/events.jsonl").open(encoding="utf-8") as events:
        first_event = next((json.loads(line) for line in events), None)
    if (
        native_program.read_bytes() != (directory / "program.py").read_bytes()
        or gate["run_id"] != record["run_id"] or gate["step"] != 0
        or gate["frozen_at"] != frozen["frozen_at"] or gate["checked_at"] < gate["frozen_at"]
        or gate["initial_observation"] != read(directory / "context.json")["initial_observation"]
        or (first_event and datetime.fromisoformat(first_event["timestamp"]).isoformat() < gate["checked_at"])
    ):
        raise ValueError("Native artifact does not attest program freezing before control")
    record["first_command_gate"] = str(case / "first-command-gate.json")
    with Path(record["trace"]).open(encoding="utf-8") as actions:
        line = next(actions, None)
    record["first_action"] = json.loads(line)["action"] if line else None
    return record


def _result(root, slot):
    directory = _attempt_dir(root, slot)
    actor_slot = root / "actors" / slot
    actor_receipt = actor_slot / "receipt.json"
    dispatch = actor_slot / "dispatch.json"
    compilation = directory / "compilation.json"
    frozen = directory / "frozen.json"
    case = root / "execution" / slot
    result = {
        "slot": slot, "state": "not_started", "generation": None, "compilation": None,
        "execution": None, "submission": read(dispatch)["submission"] if dispatch.is_file() else None,
        "context": str(directory / "context.json") if (directory / "context.json").is_file() else None,
        "frozen_program": str(directory / "program.py") if frozen.is_file() else None,
    }
    if actor_receipt.is_file():
        generation = read(actor_receipt)
        result["generation"] = generation
        result["state"] = (
            "generation_pending" if generation["billable_upper"] is not None
            else "compilation_pending" if generation["status"] == "completed"
            else "generation_failure"
        )
    elif dispatch.is_file():
        result["state"] = "generation_pending"
    if compilation.is_file():
        result["compilation"] = read(compilation)
        result["state"] = (
            "compilation_failure" if result["compilation"]["status"] == "failed"
            else "execution_pending"
        )
    if frozen.is_file():
        seal = read(frozen)
        source = open_actor.source(actor_slot)
        if (
            seal["fixture_submission"] != result["submission"]
            or seal["frozen_at"] < result["compilation"]["completed_at"]
            or source is None or (directory / "program.py").read_text(encoding="utf-8") != source
            or (actor_slot / "submitted-prompt.txt").read_text(encoding="utf-8")
            != json.dumps(read(directory / "context.json"), ensure_ascii=False, sort_keys=True)
        ):
            raise ValueError("Frozen program or context differs from its provider generation")
    if (case / "receipt.json").is_file():
        record = _native(root, slot)
        result["execution"] = record
        result["state"] = (
            "success" if record["verified"] and record["success"]
            else "execution_failure" if record["verified"] or record["state"] == "terminal_failure"
            else "execution_pending"
        )
    elif case.exists():
        result["state"] = "execution_pending"
        if run := _attempt_run(case):
            observed = open_budget.partial_cost(run)
            result["execution"] = {
                "run_id": run.name, "run": str(run), "verified": False,
                "steps": observed.get("steps_executed"), "wall_s": observed.get("wall_s"),
                "tool_calls": observed.get("tool_calls"),
                "simulator_s": observed.get("simulator_duration_s"),
            }
    return result


def write_feedback(root, request_id, *, attempt=0):
    """Install only a completed attempt's public projection into the independent D2 area."""
    with _stage_lock(root):
        grant = _permission(root, request_id)
        if not grant["feedback_writes"] or type(attempt) is not int or not 0 <= attempt <= grant["retries"]:
            raise ValueError("D2 target-feedback writes require a separate grant")
        slot = _slot(request_id, attempt)
        record = _result(root, slot)["execution"]
        if not record or not record["verified"]:
            raise ValueError("Target feedback needs a verified executed attempt")
        pair = read(Path(record["pair"]))
        runtime = read(Path(record["native_program_result"]))["result"]
        public = {
            "policy_failure": runtime.get("failed_phase") if runtime else None,
            "policy_diagnostics": pair["public_policy_diagnostics"],
            "public_samples": pair["public_samples"],
        }
        feedback = {"request_id": request_id, "attempt": attempt, "native_run_id": record["run_id"],
                    "permission_id": grant["permission_id"], "public": public}
        _save(root / "d2" / request_id / f"feedback-{attempt}.json", feedback)
        return feedback


def report(root):
    """Read back original first-attempt results, D2 history and fixture-only meters."""
    config = _registration(root)
    requests = {}
    runs = {}
    attempt_counts = {"D1": 0, "D2": 0}
    for request_id in config["requests"]:
        first = _result(root, request_id)
        grant = _permission(root, request_id)
        retries = [_result(root, _slot(request_id, index)) for index in range(1, grant["retries"] + 1)]
        requests[request_id] = {"first": first, "d2": retries, "d2_permission": grant}
        for mode, cases in (("D1", [first]), ("D2", retries)):
            attempt_counts[mode] += sum(case["state"] != "not_started" for case in cases)
            for case in cases:
                execution = case["execution"]
                if execution and execution["run_id"]:
                    runs[execution["run_id"]] = execution
    accounting = open_actor.status(root)
    return {
        "kind": KIND, "evidence_class": "synthetic", "scoring_version": config["scoring_version"],
        "registered_first_slots": len(requests), "requests": requests,
        "first_states": dict(Counter(row["first"]["state"] for row in requests.values())),
        "fixture_attempts": attempt_counts, "fixture_provider": accounting["provider_accounting"],
        "fixture_execution": {
            "native_runs": len(runs), "native_run_ids": sorted(runs),
            **{field: sum(run[field] or 0 for run in runs.values())
               for field in ("steps", "wall_s", "tool_calls", "simulator_s")},
        },
        "project_actual": {"simulator_starts": 0, "model_entries": 0, "probes": 0, "real_robot_runs": 0,
                           "paid_resources": 0, "model_usage": accounting["real_model_usage"]},
    }


class _FixtureProvider:
    """Local test double with terminal storage that survives transport loss."""

    def __init__(self, root, *, fault=None):
        self.root = root / "provider"
        self.fault = fault

    def __call__(self, config, operation, **packet):
        contract = provider.contract(config)
        if operation == "capabilities":
            return {**contract, **dict.fromkeys(provider.REQUIRED_CAPABILITIES, True)}
        submission = packet["submission"]
        terminal = self.root / f"{submission}.json"
        if operation == "lookup":
            _save(self.root / f"{submission}.lookup.json", {"submission": submission})
            return read(terminal) if terminal.is_file() else {
                **contract, "submission": submission, "state": "not_found",
            }
        if operation != "submit" or terminal.exists():
            raise ValueError("A fixture attempt must submit once or look up the original identity")
        context = json.loads(packet["prompt"])
        experience = context["source_experience"]
        feedback = context.get("target_feedback", {})
        candidate = experience["default_candidate"]
        if feedback.get("policy_failure") == "opening_hold":
            candidate = experience["retry_candidate"]
        # The new approach is observable in the first native command. The
        # remainder uses the existing public opening and pickup implementation.
        initial_wrist = context["initial_observation"]["joint_positions_rad"][-1]
        movement = (
            'entry_joints = list(get_robot_state().joint_positions["primary"])\n'
            f'entry_joints[-1] = {initial_wrist + .010!r}\n'
            'if not move_to_joints(entry_joints, max_steps=12).ok:\n'
            '    fail(result, "generated_entry_motion", "entry_motion_failed")\n'
            'elif not close_gripper().ok:'
        )
        template = experience["programs"][candidate]
        source = template.replace("if not close_gripper().ok:\n    fail(result", movement + "\n    fail(result")
        if self.fault == "invalid":
            source = "import os\nresult = {}\n"
        result = {
            **contract, **packet, "state": "terminal", "entered_calls": 1,
            "source": source, "usage": {"input": 12_000, "output": 6200, "reasoning_output": 130},
        }
        _save(terminal, result)
        if self.fault == "disconnect":
            raise provider.TransportError("Fixture persisted the terminal before disconnecting")
        return result


def exercise(root, source_report):
    """Drive source context through disconnected, invalid, and separately authorized attempts."""
    root.mkdir(parents=True, exist_ok=False)
    evidence = read(source_report)
    if evidence["evidence_class"] != "synthetic":
        raise ValueError("The D1 rehearsal uses the archived source fixture")
    source_rows = [
        {"run_id": row["run_id"], "candidate": row["planned_u"], "success": row["success"],
         "source_workorder": row["goal"], "failure": row["failure_reason"]}
        for row in evidence["rows"] if row["goal"] == INSPECTION and row["verified"]
    ]
    if len(source_rows) != 4:
        raise ValueError("D1 needs the four first-batch source fixture outcomes")
    actor = {
        **read(open_actor.DEFAULT_CONFIG),
        "backend": provider.FIXTURE, "model": "first-program-fixture-v1",
        "max_calls": 3, "max_model_input": 45_000, "max_model_output": 24_000,
        "max_output_bytes": 24_000,
        "provider": {"identity": "first-program-fixture", "bounds": {"calls": 1, "input": 15_000, "output": 8000}},
    }
    requests = [
        workorder_request(WORKER_MODULE, public_workorder(LEFT), slot=slot, seed=0, condition="returning",
                          partition=PARTITION, q="closed_entry", u="generated")
        for slot in ("first-program", "invalid-program")
    ]
    register(root, requests, actor, {
        "version": "directional-source-fixture-v1", "rows": source_rows,
        "retrieval": "fixed_source_context", "evidence_class": "synthetic",
        "default_candidate": "A", "retry_candidate": "B",
        "programs": {
            candidate: (source_report.parent / "programs" / f"{candidate}.py").read_text(encoding="utf-8")
            for candidate in ("A", "B")
        },
    })
    _save(root / "source-report.json", {"path": str(source_report), "run_ids": [row["run_id"] for row in source_rows]})
    pending = advance(root, "first-program", _FixtureProvider(root, fault="disconnect"))
    _save(root / "submission-pending.json", pending)
    first = advance(root, "first-program", _FixtureProvider(root))
    invalid = advance(root, "invalid-program", _FixtureProvider(root, fault="invalid"))
    if (
        pending["state"] != "generation_pending" or pending["execution"] is not None
        or first["submission"] != pending["submission"] or first["state"] != "execution_failure"
        or invalid["state"] != "compilation_failure"
    ):
        raise ValueError("The D1 fixture missed the pending, failed-control or invalid-source disposition")
    _save(root / "recovered-first.json", first)

    denials = {}
    for name, action in (
        ("feedback_without_grant", partial(write_feedback, root, "first-program")),
        ("retry_without_grant", partial(advance, root, "first-program", _FixtureProvider(root), retry=1)),
    ):
        try:
            action()
        except ValueError as exc:
            denials[name] = str(exc)
        else:
            raise ValueError(f"The D2 fixture allowed {name}")
    _save(root / "d2-denials.json", denials)
    register_d2(root, "first-program", permission_id="offline-d2-grant",
                feedback_writes=True, retries=1)
    write_feedback(root, "first-program")
    retry = advance(root, "first-program", _FixtureProvider(root), retry=1)
    if retry["state"] != "success" or _result(root, "first-program") != first:
        raise ValueError("The D2 fixture must succeed and preserve the D1 terminal")
    result = report(root)
    _save(root / "report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--source-report", type=Path,
                        default=Path("outputs/v3-workorders/directional-fixture/report.json"))
    parser.add_argument("action", nargs="?", choices=("exercise", "report"))
    args = parser.parse_args()
    if args.worker and args.output_root and args.action is None:
        _worker(args.output_root)
        return
    if args.worker or args.archive is None or args.action is None:
        parser.error("Choose --archive with exercise or report")
    root = args.archive.resolve()
    result = exercise(root, args.source_report) if args.action == "exercise" else report(root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
