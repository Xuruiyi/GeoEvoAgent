"""Versioned CaP fragments and deterministic compilation for the V0 mechanism task."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from pathlib import Path

from geoevo.slider_program import ENTRY, FULL, FULL_LIFT, PROBE, SHORT, SHORT_LIFT

PUBLIC_GOAL = "Push the red slider open along its rail, then lift the hand clear of it."
BINDING_VERSION = "slider-rgbd-v1"
READOUT_VERSION = "eef-x-delta-m-v1"


@dataclass(frozen=True, slots=True)
class ProgramSpec:
    """A named source fragment with its origin and public calling contract."""

    version: str
    kind: str
    entry: str
    source: str
    origin: str
    parent: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"q", "u"} or not self.version:
            raise ValueError("A capability requires a version and kind q or u")
        body = ast.parse(self.source).body
        if len(body) != 1 or not isinstance(body[0], ast.FunctionDef):
            raise ValueError("A capability must contain exactly one function definition")
        function = body[0]
        if function.name != self.entry or ast.unparse(function.args) != "report":
            raise ValueError(f"A capability must define {self.entry}(report)")
        if function.decorator_list or function.returns is not None:
            raise ValueError("A capability cannot use decorators or annotations")


@dataclass(frozen=True, slots=True)
class Route:
    """One trial and a constant or one-threshold control selector."""

    q: str
    low: str
    high: str | None = None
    threshold: float | None = None

    def __post_init__(self) -> None:
        if (self.high is None) != (self.threshold is None):
            raise ValueError("A split needs a high-branch control and a threshold")
        if self.high == self.low:
            raise ValueError("A split must select distinct controls")

    def choose(self, response: float) -> str:
        if self.high is not None and response > self.threshold:
            return self.high
        return self.low


@dataclass(frozen=True, slots=True)
class CompiledArtifact:
    version: str
    parent: str | None
    route: Route
    dependencies: tuple[ProgramSpec, ...]
    source: str
    max_steps: int
    goal: str = PUBLIC_GOAL
    binding_version: str = BINDING_VERSION
    readout_version: str = READOUT_VERSION

    def manifest(self) -> dict[str, object]:
        manifest = asdict(self)
        manifest.pop("source")
        return manifest


def load(directory: Path) -> CompiledArtifact:
    """Load and cross-check frozen source, route and the exact component definitions."""
    import json

    manifest = json.loads((directory / "program.json").read_text(encoding="utf-8"))
    route = Route(**manifest.pop("route"))
    dependencies = tuple(ProgramSpec(**item) for item in manifest.pop("dependencies"))
    artifact = bundle(route=route, pool=dependencies, **manifest)
    if (directory / "program.py").read_text(encoding="utf-8") != artifact.source:
        raise ValueError("Frozen source does not match its dependencies")
    return artifact


# This same CaP binding and readout run in the training pairs and frozen program.
_PUBLIC_HELPERS = """
def bind(observation, goal):
    if goal != public_goal:
        return {"valid": False, "error": "unsupported_public_goal"}
    camera = observation.cameras["agentview"]
    rgb = camera.rgb
    red = rgb[:, :, 0]
    mask = (red > 1.5 * rgb[:, :, 1]) & (red > 1.5 * rgb[:, :, 2])
    mask = mask & (camera.depth_m > 0)
    rows, cols = mask.nonzero()
    count = len(rows)
    if count < 8:
        return {"valid": False, "error": "invalid_slider_rgbd"}
    return {
        "valid": True,
        "pixel_center_uv": (sum(cols.tolist()) / count, sum(rows.tolist()) / count),
        "depth_m": sum(camera.depth_m[rows, cols].tolist()) / count,
        "camera_frame": camera.frame,
        "camera_timestamp_s": camera.timestamp_s,
    }


def readout(before, after):
    start = before.robot_state.end_effector_poses["primary"]
    end = after.robot_state.end_effector_poses["primary"]
    return float(end.position[0] - start.position[0])


def remember_error(report, phase, motion):
    if motion.ok:
        return True
    report["failed_phase"] = phase
    report["motion_error"] = str(motion.error)
    return False


def move(report, phase, target, tolerance=0.015, max_steps=90):
    return remember_error(
        report, phase, move_to_joints(target, tolerance=tolerance, max_steps=max_steps)
    )
"""

_PUBLIC_MAIN = """
context = get_task_context()
result = {"task_context": context, "q_started": False, "u_started": False, "constraints": []}
initial = get_observation("agentview")
result["binding"] = bind(initial, context.language)
if not result["binding"]["valid"]:
    result["failed_phase"] = "bind"
    result["motion_error"] = result["binding"]["error"]
elif remember_error(result, "close_gripper", close_gripper()) and move(result, "prefix", entry):
    result["before_q"] = get_observation("agentview")
    result["q_started"] = True
    result["selected_q"] = trial_name
    q_ok = trial_entry(result)
    result["after_q"] = get_observation("agentview")
    if q_ok:
        response_binding = bind(result["after_q"], context.language)
        if not response_binding["valid"]:
            result["failed_phase"] = "q_response"
            result["motion_error"] = response_binding["error"]
        else:
            response = readout(result["before_q"], result["after_q"])
            result["response"] = response
            result["u_started"] = True
            if threshold is not None and response > threshold:
                result["selected_u"] = high_name
                high_entry(result)
            else:
                result["selected_u"] = low_name
                low_entry(result)
            result["after_u"] = get_observation("agentview")
"""


def bundle(
    *,
    version: str,
    parent: str | None,
    route: Route,
    pool: tuple[ProgramSpec, ...],
    max_steps: int = 300,
    goal: str = PUBLIC_GOAL,
    binding_version: str = BINDING_VERSION,
    readout_version: str = READOUT_VERSION,
) -> CompiledArtifact:
    """Resolve exact fragment versions and bundle a single public CaP program."""
    if max_steps < 1 or not version:
        raise ValueError("A compiled version and a positive step budget are required")
    if (binding_version, readout_version) != (BINDING_VERSION, READOUT_VERSION):
        raise ValueError("Unsupported binding or readout version")
    by_key = {(entry.kind, entry.version): entry for entry in pool}
    if len(by_key) != len(pool):
        raise ValueError("Duplicate capability identity")
    try:
        trial = by_key["q", route.q]
        low = by_key["u", route.low]
        high = None if route.high is None else by_key["u", route.high]
    except KeyError as exc:
        raise ValueError(f"Missing route dependency: {exc.args[0]}") from exc
    dependencies = (trial, low) if high is None else (trial, low, high)
    if len({fragment.entry for fragment in dependencies}) != len(dependencies):
        raise ValueError("Duplicate capability function name")
    assignments = (
        f"public_goal = {goal!r}\nentry = {ENTRY!r}\n"
        f"trial_name = {trial.version!r}\nlow_name = {low.version!r}\n"
        f"high_name = {None if high is None else high.version!r}\n"
        f"threshold = {route.threshold!r}\ntrial_entry = {trial.entry}\nlow_entry = {low.entry}\n"
        f"high_entry = {'None' if high is None else high.entry}\n"
    )
    source = "\n".join(
        [
            _PUBLIC_HELPERS,
            *(fragment.source for fragment in dependencies),
            assignments,
            _PUBLIC_MAIN,
        ]
    )
    return CompiledArtifact(
        version,
        parent,
        route,
        dependencies,
        source,
        max_steps,
        goal,
        binding_version,
        readout_version,
    )


def initial_pool() -> tuple[ProgramSpec, ...]:
    """The accepted M1 waypoints, written as reusable trial and control fragments."""
    empty = ProgramSpec("empty", "q", "q_empty", "def q_empty(report):\n    return True\n", "m1")
    probe = ProgramSpec(
        "probe",
        "q",
        "q_probe",
        f"def q_probe(report):\n    return move(report, 'q', {PROBE!r})\n",
        "m1",
    )

    def control(name: str, stroke: tuple, withdraw: tuple) -> ProgramSpec:
        entry = "u_" + name
        source = f"""def {entry}(report):
    for target in {stroke!r}:
        if not move(report, "u_stroke", target):
            return False
    report["after_stroke"] = get_observation("agentview")
    return move(report, "u_withdraw", {withdraw!r})
"""
        return ProgramSpec(name, "u", entry, source, "m1")

    return (
        empty,
        probe,
        control("full", (PROBE, FULL), FULL_LIFT),
        control("short", (SHORT,), SHORT_LIFT),
    )
