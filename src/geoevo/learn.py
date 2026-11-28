"""Fit a shallow route on actual balanced crossing and request an ASPIRE actor revision."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import permutations
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from cap_harness.artifacts import atomic_json
from geoevo.capabilities import ProgramSpec, Route


@dataclass(frozen=True, slots=True)
class RouteScore:
    route: Route
    groups: int
    supported: int
    branch_hits: tuple[int, int]
    successes: float | None
    violations: float | None
    mean_steps: float | None

    @property
    def complete(self) -> bool:
        return bool(self.groups and self.supported == self.groups and self.successes is not None)


@dataclass(frozen=True, slots=True)
class RouterFit:
    route: Route | None
    scores: tuple[RouteScore, ...]

    def report(self) -> dict[str, object]:
        return asdict(self)


def _response(item: dict) -> float | None:
    value = item.get("response")
    if (
        isinstance(value, (int, float))
        and math.isfinite(value)
        and item.get("q_response_valid", True)
    ):
        return float(value)
    return None


def _score(route: Route, blocks: dict) -> RouteScore:
    """Use real matched paths in each balanced block. A missing path has no reward estimate."""
    controls = (route.low,) if route.high is None else (route.low, route.high)
    total_success = total_violations = total_steps = 0.0
    hits = [0, 0]
    supported = 0
    for cells in blocks.values():
        if any(not cells.get((route.q, u)) for u in controls):
            continue
        matches = []
        cell_hits = [0, 0]
        unknown_split = False
        for u in controls:
            for row in cells[route.q, u]:
                if route.high is None or row.get("u_started") is False:
                    matches.append(row)
                    continue
                value = _response(row)
                if value is None or row.get("u_started") is not True:
                    unknown_split = True
                elif route.choose(value) == u:
                    cell_hits[0 if u == route.low else 1] += 1
                    matches.append(row)
        if not matches or unknown_split:
            continue
        supported += 1
        hits[0] += cell_hits[0]
        hits[1] += cell_hits[1]
        total_success += sum(
            row.get("task_success") is True and row.get("program_ok") is True for row in matches
        ) / len(matches)
        total_violations += sum(bool(row.get("constraints")) for row in matches) / len(matches)
        total_steps += sum(
            row["steps_executed"] if row.get("steps_executed") is not None else row["max_steps"]
            for row in matches
        ) / len(matches)
    complete = supported == len(blocks) and supported > 0
    if route.high is not None and not all(hits):
        complete = False
    return RouteScore(
        route,
        len(blocks),
        supported,
        tuple(hits),
        total_success / supported if complete else None,
        total_violations / supported if complete else None,
        total_steps / supported if complete else None,
    )


def _rank(score: RouteScore) -> tuple:
    return (
        score.violations if score.complete else math.inf,
        -score.successes if score.complete else math.inf,
        score.mean_steps if score.complete else math.inf,
        score.route.high is not None,
        score.route.q != "empty",
        score.route.q,
        score.route.low,
        score.route.high or "",
        score.route.threshold or 0.0,
    )


def fit_router(
    receipts: Iterable[dict],
    *,
    trials: tuple[str, ...],
    controls: tuple[str, ...],
    allow_split: bool = True,
) -> RouterFit:
    """Enumerate V0 constants and supported response thresholds on development crossing only."""
    blocks = defaultdict(lambda: defaultdict(list))
    responses = defaultdict(set)
    for row in receipts:
        if row.get("partition") != "development":
            raise ValueError("Only development requests may fit a route")
        if row["q"] not in trials or row["u"] not in controls:
            continue
        block = (row["condition"], row["goal"], row["seed"], row.get("repeat", 1))
        blocks[block][row["q"], row["u"]].append(row)
        value = _response(row)
        if value is not None:
            responses[row["q"]].add(value)
    routes = [Route(q, u) for q in trials for u in controls]
    if allow_split:
        for q in trials:
            values = sorted(responses[q])
            for left, right in zip(values, values[1:]):
                for low, high in permutations(controls, 2):
                    routes.append(Route(q, low, high, left + (right - left) / 2.0))
    scores = tuple(sorted((_score(route, blocks) for route in routes), key=_rank))
    fit = next((score.route for score in scores if score.complete), None)
    return RouterFit(fit, scores)


def workset(receipts: Iterable[dict]) -> list[dict[str, object]]:
    """Give the actor public response and completed-request outcomes from development only."""
    evidence = []
    for row in receipts:
        if row.get("partition") != "development":
            raise ValueError("Only development evidence may reach the actor")
        evidence.append(
            {
                key: row.get(key)
                for key in (
                    "q",
                    "u",
                    "response",
                    "q_response_valid",
                    "u_started",
                    "task_success",
                    "steps_executed",
                    "failed_phase",
                    "constraints",
                )
            }
        )
    return evidence


def propose_prompt(goal: str, pool: tuple[ProgramSpec, ...], receipts: Iterable[dict]) -> str:
    """Stage a bounded actor dispatch like the upstream coordinator's prompt artifacts."""
    evidence = json.dumps(workset(receipts), indent=2)
    fragments = "\n".join(item.source.rstrip() for item in pool)
    return f"""You are the ASPIRE simulation CaP actor for one bounded source-development revision.
Return a JSON object whose only field is `source`, containing Python source. Write exactly one
new executable candidate `def u_actor(report):`. Do not use tools, simulator access, files, or
other sources. The coordinator will run all development, independent selection and regression.

Public task: {goal}
The candidate starts after closing the gripper, reaching the calibrated entry, and executing an
empty trial or one short push. `report["before_q"]` and `report["after_q"]` are public observations.
`get_observation("agentview")` exposes a camera with `rgb` and metric `depth_m`, and a robot state
with `joint_positions["primary"]` and `end_effector_poses["primary"].position`. The report's
`response` is its measured end-effector x displacement during Q, in meters, in the robot base.
`move(report, phase, target, tolerance=0.015, max_steps=90)` executes a public Panda seven-radian
joint target and returns a bool, setting a failure reason on motion failure. The overall budget is
300 simulator steps including prefix, trial, control, and withdrawal. Keep the public `after_stroke`
observation before withdrawing and return the bool from the withdrawal. Use only the shared helper,
public observation, standard expressions and loops. NumPy arrays support arithmetic and indexing.
The known-good waypoints below are permitted. Improve the continuation efficiency or robustness
with a meaningful, bounded use of legal feedback. Preserve both the opening and clear-hand endpoint.
Provide just one candidate function in the JSON so the host can pack it and measure its performance.

Initial source pool:
{fragments}

Actual source-development results:
{evidence}
"""


def _source(response: str) -> str:
    value = json.loads(response)
    if (
        not isinstance(value, dict)
        or set(value) != {"source"}
        or not isinstance(value["source"], str)
    ):
        raise ValueError("Actor response must contain one source string")
    return value["source"]


def dispatch_actor(
    prompt: str,
    directory: Path,
    *,
    model: str | None = None,
    timeout_s: int = 180,
) -> str:
    """Run one real Codex-backed ASPIRE actor call and preserve its unedited response and usage."""
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "prompt.txt").write_text(prompt, encoding="utf-8")
    schema = {
        "type": "object",
        "properties": {"source": {"type": "string"}},
        "required": ["source"],
        "additionalProperties": False,
    }
    atomic_json(directory / "response-schema.json", schema)
    executable = shutil.which("codex")
    receipt = {
        "role": "ASPIRE actor",
        "backend": "codex exec",
        "model": model,
        "requested_calls": 1,
        "completed_calls": 0,
        "timeout_s": timeout_s,
    }
    started = time.monotonic()
    try:
        if executable is None:
            raise ValueError("The ASPIRE Codex actor executable is unavailable")
        command = [
            executable,
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "--json",
            "--output-schema",
            str(directory / "response-schema.json"),
            "--output-last-message",
            str(directory / "response.json"),
        ]
        if model is not None:
            command.extend(("--model", model))
        with (
            tempfile.TemporaryDirectory(prefix="geoevo-actor-") as isolated,
            (directory / "events.jsonl").open("w", encoding="utf-8") as events,
            (directory / "stderr.txt").open("w", encoding="utf-8") as stderr,
        ):
            completed = subprocess.run(
                [*command, "-"],
                input=prompt,
                encoding="utf-8",
                cwd=isolated,
                stdout=events,
                stderr=stderr,
                timeout=timeout_s,
                check=False,
            )
        receipt["exit_code"] = completed.returncode
        if completed.returncode != 0:
            raise ValueError(f"ASPIRE actor exited with code {completed.returncode}")
        receipt["completed_calls"] = 1
        source = _source((directory / "response.json").read_text(encoding="utf-8"))
        receipt["status"] = "completed"
        return source
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        receipt.update(status="failed", error=str(exc))
        raise
    finally:
        receipt["wall_s"] = round(time.monotonic() - started, 6)
        atomic_json(directory / "receipt.json", receipt)


def intake_actor(response_path: Path, origin_path: Path, directory: Path) -> str:
    """Preserve a separately dispatched ASPIRE actor's raw response and its execution receipt."""
    origin = json.loads(origin_path.read_text(encoding="utf-8"))
    if origin.get("role") != "ASPIRE actor" or origin.get("completed_calls") != 1:
        raise ValueError("An actor execution receipt with one completed call is required")
    response = response_path.read_text(encoding="utf-8")
    source = _source(response)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "response.json").write_text(response, encoding="utf-8")
    atomic_json(directory / "receipt.json", origin)
    return source


def revise(source: str, *, parent: str = "full") -> ProgramSpec:
    """Bind the untouched actor source to a new pilot capability version."""
    return ProgramSpec("actor-1", "u", "u_actor", source, "aspire_actor", parent)
