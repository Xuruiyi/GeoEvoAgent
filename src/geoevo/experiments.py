"""Execute independent Robosuite requests with one continuous CaP episode each."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import TYPE_CHECKING

from cap_harness.artifacts import RunRecorder, atomic_json

if TYPE_CHECKING:
    from cap_harness.robosuite.adapter import RobosuiteAdapter
    from cap_harness.robosuite.registry import RobosuiteTaskMetadata


@dataclass(frozen=True, slots=True)
class ExperimentRequest:
    """Host-only assignment. CaP code receives the goal via the public context."""

    slot: str
    seed: int = 1
    partition: str = "development"
    condition: str = "m1"
    goal: str = "open_clear"
    q: str = "empty"
    u: str = "full"
    version: str = "m1"
    repeat: int = 1
    max_steps: int = 300
    timeout_s: float = 90
    invalid_sensor: bool = False
    sampling: dict[str, object] | None = None

    def __post_init__(self) -> None:
        if not self.slot or self.slot in {".", ".."} or Path(self.slot).name != self.slot:
            raise ValueError("slot must be a single directory name")
        positive_budget = self.max_steps > 0 and 0 < self.timeout_s < float("inf")
        if self.seed < 0 or self.repeat < 1 or not positive_budget:
            raise ValueError("seed must be non-negative and repeat and budgets must be positive")

    @property
    def workorder(self) -> dict | None:
        return None

    @staticmethod
    def from_dict(assignment: Mapping[str, object]) -> ExperimentRequest:
        """Read either wire format without adding fields to legacy identities."""
        request_class = StructuredExperimentRequest if "workorder" in assignment else ExperimentRequest
        return request_class(**assignment)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class StructuredExperimentRequest(ExperimentRequest):
    """The work-order extension of the original assignment schema."""

    workorder: dict = field()

    def __post_init__(self) -> None:
        ExperimentRequest.__post_init__(self)
        if not isinstance(self.workorder, dict) or self.workorder.get("goal") != self.goal:
            raise ValueError("The host assignment and public work order must bind the same goal")
        object.__setattr__(self, "workorder", deepcopy(self.workorder))


@dataclass(frozen=True, slots=True)
class Pair:
    """Handwritten trial and control identities, with a predeclared M1 expectation."""

    q: str
    u: str
    expected_task_success: bool


PANEL = {
    "empty-full-1": Pair("empty", "full", True),
    "probe-full-1": Pair("probe", "full", True),
    "empty-full-2": Pair("empty", "full", True),
    "probe-full-2": Pair("probe", "full", True),
    "empty-short": Pair("empty", "short", False),
}
PHASES = ("before_q", "after_q", "after_stroke", "after_u")


def _execute_first_program(run, **options):
    """Collect executed source lines from the program prepared at this reset."""
    executed = set()

    def trace_line(frame, event, _arg):
        if event == "line":
            executed.add(frame.f_lineno)
        return trace_line

    def trace_program(frame, _event, _arg):
        if frame.f_code.co_filename == "<generated-program>":
            return trace_line
        return None

    previous = sys.gettrace()
    sys.settrace(trace_program)
    try:
        return run(**options), sorted(executed)
    finally:
        sys.settrace(previous)


def execute_episode(
    request: ExperimentRequest,
    case_dir: Path,
    *,
    task: RobosuiteTaskMetadata | None = None,
    adapter_factory: Callable[..., RobosuiteAdapter] | None = None,
    save_public_entry: bool = False,
    save_public_stages: tuple[str, ...] = (),
    host_constraint_events: Callable[[Mapping[str, object]], Iterable[str]] | None = None,
    host_evaluate: Callable[..., Mapping[str, object]] | None = None,
    public_workorder: dict | None = None,
    host_project: Callable[[dict], dict] | None = None,
    prepare_program: Callable | None = None,
) -> None:
    """Own one Robosuite reset, one public program, host scoring, and teardown."""
    from cap_harness.api import CapApi
    from cap_harness.registry import ROBOSUITE_PUBLIC_TOOL_NAMES
    from cap_harness.run import run_program_with_api
    from geoevo.robosuite_bridge import CAMERA, CAMERA_SIZE, TASK, make_adapter, read_public_sample

    task = TASK if task is None else task
    adapter_factory = make_adapter if adapter_factory is None else adapter_factory
    recorder = RunRecorder(
        output_root=case_dir,
        benchmark="robosuite",
        suite=task.suite_name,
        task_id=task.task_id,
        task_name=task.task_name,
        seed=request.seed,
        max_steps=request.max_steps,
        camera_width=CAMERA_SIZE,
        camera_height=CAMERA_SIZE,
        init_mode="seeded",
        flat_layout=True,
    )
    try:
        adapter = adapter_factory(
            recorder,
            max_steps=request.max_steps,
            condition=request.condition,
            goal=request.goal,
            invalid_sensor=request.invalid_sensor,
            **({"public_workorder": public_workorder} if public_workorder is not None else {}),
        )
        try:
            with recorder.timing.measure("reset"):
                reset = adapter.reset(task.task_ref, request.seed)
            if prepare_program is not None:
                prepare_program(reset, recorder)
            initial_endpoint = adapter.native_env.endpoint()
            api = CapApi(adapter, default_camera=CAMERA, recorder=recorder)
            public_context = api.get_task_context()
            options = {"api": api, "program_path": case_dir / "program.py",
                       "extension_allowlist": ROBOSUITE_PUBLIC_TOOL_NAMES, "recorder": recorder}
            executed_lines = None
            if prepare_program is None:
                execution = run_program_with_api(**options)
            else:
                execution, executed_lines = _execute_first_program(run_program_with_api, **options)
            endpoint = adapter.native_env.endpoint()
            host_task_success = adapter.check_success()
        finally:
            adapter.close()

        result = execution.result if isinstance(execution.result, Mapping) else {}
        score = None if host_evaluate is None else host_evaluate(initial_endpoint, endpoint, result)
        if score is not None:
            host_task_success = bool(score["success"])
        entry_file = None
        if save_public_entry or save_public_stages:
            import numpy as np

            snapshots = {"reset": reset, "before_q": result.get("before_q")}
            frames = {}
            for phase, observation in snapshots.items():
                if observation is not None:
                    camera = observation.cameras[CAMERA]
                    frames[f"{phase}_rgb"] = camera.rgb
                    frames[f"{phase}_depth_m"] = camera.depth_m
            for phase in save_public_stages:
                observation = result.get(phase)
                if observation is None:
                    continue
                for name, camera in observation.cameras.items():
                    prefix = f"{phase}_{name}"
                    frames[f"{prefix}_rgb"] = camera.rgb
                    frames[f"{prefix}_depth_m"] = camera.depth_m
                    frames[f"{prefix}_intrinsics"] = camera.intrinsics
                    frames[f"{prefix}_pose"] = camera.camera_pose.as_matrix()
            entry_file = "episode/public-entry.npz"
            np.savez_compressed(recorder.root / entry_file, **frames)
        samples = {"reset": read_public_sample(reset)}
        for phase in PHASES:
            if phase in result:
                samples[phase] = read_public_sample(result[phase])
        q_response = measure_q_response(samples)
        program_ok = bool(execution.ok and "failed_phase" not in result)
        physical_constraints = list(host_constraint_events(endpoint)) if host_constraint_events else []
        constraints = physical_constraints.copy()
        if recorder.terminal_reason == "step_limit" or (
            recorder.truncated and recorder.step_count == request.max_steps
        ):
            reason = "step_limit"
            constraints.append(reason)
        elif recorder.truncated:
            reason = "environment_truncated"
            constraints.append(reason)
        elif not program_ok:
            reason = "program_error"
        else:
            reason = "task_succeeded" if host_task_success and not constraints else "program_completed"
        task_success = bool(host_task_success and program_ok and not constraints)

        failure = result.get("motion_error")
        if not execution.ok and execution.error is not None:
            failure = execution.error.message
        if not task_success and failure is None:
            if constraints:
                failure = constraints[0]
            elif score is not None:
                failure = score["failure_reason"]
            elif not endpoint["slider_open"]:
                failure = "slider_short_of_open"
            elif not endpoint["hand_clear"]:
                failure = "hand_not_clear"
            else:
                failure = "successor_incomplete"
        q_started, u_started = result.get("q_started"), result.get("u_started")
        actual_q = result.get("selected_q", request.q) if q_started is True else None
        actual_u = result.get("selected_u", request.u) if u_started is True else None
        design = request.sampling or {}
        sampling = {
            **design,
            "p_q": design.get("p_q") if q_started is True else None,
            "p_u": design.get("p_u") if u_started is True else None,
        }
        response = result.get("response")
        if "response" not in result and q_response["valid"]:
            response = q_response["slider_visible_delta_m"][0]
        pair = {
            "case_id": request.slot,
            "run_id": recorder.run_id,
            "seed": request.seed,
            "planned": request.to_dict(),
            "q_started": q_started,
            "u_started": u_started,
            "actual_q": actual_q,
            "actual_u": actual_u,
            "sampling": sampling,
            "failed_phase": result.get("failed_phase"),
            "failure_reason": failure,
            "public_task_context": public_context,
            "public_samples": samples,
            "public_entry_frames": entry_file,
            "readout_resolution_m": result.get("readout_resolution_m"),
            "public_policy_diagnostics": result.get("policy_diagnostics"),
            "q_response": q_response,
            "response": response,
            "constraints": constraints,
            "program_constraints": result.get("constraints", ()),
            "tool_calls": len(execution.calls),
            "host_evaluation": {
                "initial": initial_endpoint,
                "final": endpoint,
                "endpoint_success": host_task_success,
                **({"score": score} if score is not None else {}),
            },
            "environment_closed": True,
        }
        if executed_lines is not None:
            pair["prepared_program_lines_executed"] = executed_lines
        if host_project is not None:
            from geoevo.workorder_events import gripper_events

            recorder.events.flush()
            pair["public_gripper_events"] = gripper_events(recorder.root)
            projection = host_project(pair)
            gate = projection["handoff"]
            terminal = projection["terminal"]
            handoff_ok = not terminal["successor_required"] or (gate is not None and gate["status"] == "completed")
            pair["host_evaluation"]["workorder_contract_success"] = handoff_ok and terminal["success"] is True
            if not handoff_ok:
                if task_success:
                    reason = "program_completed"
                task_success = False
                pair["failed_phase"] = pair["failed_phase"] or "handoff"
                pair["failure_reason"] = pair["failure_reason"] or (gate["status"] if gate else "handoff_unverified")
            elif terminal["success"] is not True and task_success:
                task_success = False
                reason = "program_completed"
                pair["failed_phase"] = pair["failed_phase"] or "terminal"
                pair["failure_reason"] = pair["failure_reason"] or "workorder_terminal_unverified"
            projection["failed_phase"] = pair["failed_phase"]
            projection["failure_reason"] = pair["failure_reason"]
            terminal["completed_success"] = task_success
            pair["workorder_execution"] = projection
        recorder.serializer.dump(recorder.root / "pair.json", pair)
        (recorder.root / "logs/program.stdout").write_text(execution.stdout, encoding="utf-8")
        recorder.finalize(
            program_ok=program_ok,
            task_success=task_success,
            termination_reason=reason,
            program_result=execution,
            error=execution.error or result.get("motion_error"),
        )
    except Exception as exc:
        recorder.close_incomplete(exc)
        raise


def measure_q_response(samples: dict[str, dict[str, object]]) -> dict[str, object]:
    """Compare two public snapshots without inspecting the host evaluation."""
    before, after = samples.get("before_q"), samples.get("after_q")
    if before is None or after is None:
        return {"valid": False}

    def delta(field: str) -> list[float] | None:
        start, end = before[field], after[field]
        if start is None or end is None:
            return None
        return [right - left for left, right in zip(start, end, strict=True)]

    slider = delta("slider_visible_median_m")
    dt = after["timestamp_s"] - before["timestamp_s"]
    return {
        "valid": slider is not None,
        "frame": before["frame"],
        "elapsed_simulator_s": dt,
        "slider_visible_delta_m": slider,
        "end_effector_delta_m": delta("end_effector_m"),
        "joint_delta_rad": delta("joint_positions_rad"),
    }


def run(
    request: ExperimentRequest,
    source: str,
    output_dir: Path,
    *,
    worker_module: str = "geoevo.experiments",
) -> dict[str, object]:
    """Execute one registered slot and preserve completed or partial evidence."""
    case_dir = output_dir / request.slot
    case_dir.mkdir(parents=True)
    assignment = request.to_dict()
    receipt: dict[str, object] = {
        "case_id": request.slot,
        "worker_module": worker_module,
        **assignment,
    }
    atomic_json(case_dir / "request.json", assignment)
    (case_dir / "program.py").write_text(source, encoding="utf-8")
    command = [
        sys.executable,
        "-m",
        worker_module,
        "--worker",
        "--output-root",
        str(case_dir),
    ]
    started = time.monotonic()
    with (
        (case_dir / "worker.stdout").open("w", encoding="utf-8") as stdout,
        (case_dir / "worker.stderr").open("w", encoding="utf-8") as stderr,
    ):
        try:
            completed = subprocess.run(
                command, stdout=stdout, stderr=stderr, timeout=request.timeout_s, check=False
            )
        except subprocess.TimeoutExpired:
            receipt.update(status="wall_timeout", exit_code=None)
        else:
            status = "completed" if completed.returncode == 0 else "worker_error"
            receipt.update(status=status, exit_code=completed.returncode)

    receipt["wall_s"] = round(time.monotonic() - started, 6)
    run_dir = next(case_dir.glob(f"{request.seed:04d}/run-*"), None)
    receipt.update(
        run_dir=str(run_dir.relative_to(output_dir)) if run_dir is not None else None,
        run_id=run_dir.name if run_dir is not None else None,
        program_ok=False,
        task_success=False,
        steps_executed=None,
        simulator_duration_s=None,
        termination_reason=None,
        failure_reason=None,
        failed_phase=None,
        q_started=None,
        u_started=None,
        actual_q=None,
        actual_u=None,
        q_response_valid=False,
        response=None,
        constraints=[],
        environment_closed=None,
        tool_calls=None,
    )
    if (
        receipt["status"] == "completed"
        and run_dir is not None
        and (run_dir / "outcome.json").is_file()
        and (run_dir / "pair.json").is_file()
    ):
        outcome = json.loads((run_dir / "outcome.json").read_text(encoding="utf-8"))
        evidence = json.loads((run_dir / "pair.json").read_text(encoding="utf-8"))
        receipt.update(
            program_ok=outcome["program_ok"],
            task_success=outcome["task_success"],
            steps_executed=outcome["steps_executed"],
            simulator_duration_s=outcome["simulator_duration_s"],
            termination_reason=outcome["termination_reason"],
            q_response_valid=evidence["q_response"]["valid"],
            finalization_errors=outcome["finalization_errors"],
        )
        for key in (
            "failure_reason",
            "failed_phase",
            "q_started",
            "u_started",
            "actual_q",
            "actual_u",
            "response",
            "constraints",
            "program_constraints",
            "environment_closed",
            "tool_calls",
        ):
            receipt[key] = evidence[key]
        receipt["actual_sampling"] = evidence["sampling"]
        if "workorder_execution" in evidence:
            receipt["workorder_execution"] = evidence["workorder_execution"]
    else:
        if receipt["status"] == "completed":
            receipt["status"] = "missing_evidence"
        receipt.update(
            termination_reason=receipt["status"],
            failure_reason=receipt["status"],
            actual_sampling={**(request.sampling or {}), "p_q": None, "p_u": None},
        )
        if receipt["status"] == "wall_timeout":
            receipt["constraints"] = ["wall_timeout"]
        if run_dir is not None:
            receipt.update(_incomplete_metrics(run_dir))
    atomic_json(case_dir / "receipt.json", receipt)
    return receipt


def _incomplete_metrics(run_dir: Path) -> dict[str, object]:
    identity_path = run_dir / "run.json"
    if identity_path.is_file():
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        if identity["status"] == "in_progress":
            identity.update(status="incomplete", finished_at=datetime.now(timezone.utc).isoformat())
            atomic_json(identity_path, identity)

    # A killed worker can leave a partial tail. Keep the last fully logged action.
    steps_path = run_dir / "episode/steps.jsonl"
    if not steps_path.is_file():
        return {}
    last_step = {"step_index": 0, "simulator_time_s": 0.0}
    with steps_path.open(encoding="utf-8") as step_log:
        for line in step_log:
            if line.endswith("\n"):
                last_step = json.loads(line)
    return {
        "steps_executed": last_step["step_index"],
        "simulator_duration_s": last_step["simulator_time_s"],
    }


def collect_pairs(
    items: Iterable[tuple[ExperimentRequest, str]],
    output_dir: Path,
    workers: int = 1,
    *,
    worker_module: str = "geoevo.experiments",
) -> list[dict[str, object]]:
    """Return one receipt per scheduled request, in registration order."""
    items = list(items)
    if workers < 1 or len({request.slot for request, _ in items}) != len(items):
        raise ValueError("use at least one worker and unique slots")

    def execute(item: tuple[ExperimentRequest, str]) -> dict[str, object]:
        request, source = item
        return run(request, source, output_dir, worker_module=worker_module)

    if workers == 1:
        return [execute(item) for item in items]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(execute, items))


def supervise(case_id: str, panel_dir: Path, args: argparse.Namespace) -> dict[str, object]:
    """Retain the M1 panel and its predeclared expectations."""
    from geoevo.slider_program import program_source

    pair = PANEL[case_id]
    request = ExperimentRequest(
        case_id,
        seed=args.seed,
        max_steps=args.max_steps,
        timeout_s=args.timeout_s,
        partition="m1",
        q=pair.q,
        u=pair.u,
    )
    receipt = run(request, program_source(pair.q, pair.u), panel_dir)
    receipt["expected_task_success"] = pair.expected_task_success
    receipt["passed"] = (
        receipt["program_ok"]
        and receipt["task_success"] is pair.expected_task_success
        and receipt["q_response_valid"]
        and receipt["u_started"] is True
        and receipt["environment_closed"]
        and not receipt["finalization_errors"]
    )
    atomic_json(panel_dir / case_id / "receipt.json", receipt)
    return receipt


def main() -> int:
    """Run all five M1 slots, or supervise one selected slot for diagnosis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/m1"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--timeout-s", type=int, default=90, help="wall-clock seconds per worker")
    parser.add_argument("--case", choices=tuple(PANEL), help="run one named slot")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.seed < 0 or args.max_steps < 1 or args.timeout_s < 1:
        parser.error("seed must be non-negative and budgets must be positive")
    if args.worker:
        request = ExperimentRequest(**json.loads((args.output_root / "request.json").read_text()))
        execute_episode(request, args.output_root)
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    panel_dir = args.output_root / f"panel-{stamp}"
    panel_dir.mkdir(parents=True)
    cases = (args.case,) if args.case is not None else PANEL
    receipts = []
    for case_id in cases:
        receipt = supervise(case_id, panel_dir, args)
        receipts.append(receipt)
        print(
            f"{case_id}: {receipt['status']} task_success={receipt.get('task_success')} "
            f"expected={receipt['expected_task_success']} steps={receipt.get('steps_executed')}",
            flush=True,
        )
    success = all(receipt["passed"] for receipt in receipts)
    atomic_json(panel_dir / "summary.json", {"success": success, "cases": receipts})
    print(f"summary: {panel_dir / 'summary.json'}")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
