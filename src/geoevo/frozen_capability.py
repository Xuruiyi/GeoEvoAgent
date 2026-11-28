"""Find, restore and call independently evaluated frozen capabilities."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from geoevo.experiments import ExperimentRequest

REPO = Path(__file__).resolve().parents[2]
SELECTION = REPO / "outputs/frozen-capability-delivery/selection"
RETAINER_SELECTION = REPO / "outputs/retainer-capability-delivery/selection"
M2 = REPO / "outputs/batch2/baseline-m2-parent-1"
V6 = REPO / "outputs/m3-admission/comparison"
V6_ARM = V6 / "blocks/B1/A"
TOOLS = ("get_task_context", "get_observation", "close_gripper", "move_to_joints")
APPENDED_SELECTION = "retainer-directional-append"
NATIVE_APPEND_SELECTION = "retainer-directional-native-append"
BOUNDED_BUTTON_API = "button-qualification-v6-plant-public-stop-v3"
BOUNDED_BUTTON_SELECTION = "button-qualification-ordinary"


class CapabilityError(ValueError):
    """A missing or incompatible capability, request, or execution record."""


def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise CapabilityError(f"Cannot read {path}: {error}") from error


@dataclass(frozen=True, slots=True)
class Capability:
    task: str
    goal: str
    api: str
    version: str
    successor: str
    language: str
    required_tools: tuple[str, ...]
    worker: str
    scoring: str
    parent: str | None
    selection: str


_CATALOG = {
    "slider": Capability(
        task="slider",
        goal="open_clear",
        api="slider-rgbd-v1",
        version="parent-1",
        successor="hand_clear",
        language="Push the red slider open along its rail, then lift the hand clear of it.",
        required_tools=TOOLS,
        worker="geoevo.experiments",
        scoring="geoevo.robosuite_bridge.SliderOpenAndClear",
        parent=None,
        selection="m2",
    ),
    "slider-button": Capability(
        task="slider-button",
        goal="open_press",
        api="slider-spring-button-v6",
        version="routed-B1-A-q-B1-A-u",
        successor="press_button_and_clear",
        language="Open the red slider, press the revealed blue button fully, then lift clear.",
        required_tools=TOOLS,
        worker="geoevo.m3_task",
        scoring="geoevo.m3_task.make_adapter",
        parent="common-parent",
        selection="v6",
    ),
}


@dataclass(frozen=True, slots=True)
class _Runtime:
    archive: Path
    config: str = "registration.json"
    modules: str | None = "task_sources"
    snapshots: str = "task-sources"
    adapter: str | None = None


_MANIFESTS = {"retainer": (RETAINER_SELECTION, "retainer")}
_RUNTIMES = {
    "m2": _Runtime(M2, "frozen/config.json", modules=None, snapshots="runtime/src"),
    "v6": _Runtime(V6),
    "retainer": _Runtime(
        REPO / "outputs/h3-retainer/confirmation",
        modules="freeze_modules", snapshots="frozen-source", adapter="geoevo.frozen_retainer",
    ),
}


def _catalogue_item(task: str, selection_root: Path | None) -> Capability:
    if task in _CATALOG:
        return _CATALOG[task]
    if task not in _MANIFESTS:
        raise CapabilityError(
            f"Unknown task {task!r}; available tasks: {', '.join((*_CATALOG, *_MANIFESTS))}"
        )
    root, name = _MANIFESTS[task]
    document = (selection_root or root) / name / "decision.json"
    fields = _json(document)["capability"]
    item = Capability(**{**fields, "required_tools": tuple(fields["required_tools"])})
    if (item.task, item.selection) != (task, name):
        raise CapabilityError(f"Wrong task or selection registered in {document}")
    return item


def _adapter(item: Capability):
    if item.selection == BOUNDED_BUTTON_SELECTION:
        from geoevo import frozen_button

        return frozen_button
    if item.selection == NATIVE_APPEND_SELECTION:
        from geoevo import native_promotion

        return native_promotion
    module = _RUNTIMES[item.selection].adapter
    return import_module(module) if module else None


def lookup(
    task: str, goal: str, api: str, *, version: str | None = None,
    successor: str | None = None, scoring: str | None = None, fallback_parent: bool = False,
    selection_root: Path | None = None, version_root: Path | None = None, condition: str | None = None,
) -> Capability:
    """Resolve a public task, goal and API to a capability from the frozen catalogue."""
    appended = None
    if task == "slider-button" and api == BOUNDED_BUTTON_API:
        from geoevo import frozen_button

        appended = frozen_button.lookup(version, condition)
    if version_root is not None and task == "retainer":
        from geoevo import native_promotion
        from geoevo.frozen_versions import DECISION, lookup_append

        if _json(version_root / DECISION)["kind"] in (native_promotion.KIND, native_promotion.ROUTES_KIND):
            appended = native_promotion.lookup(version_root, task, goal, api, condition)
        else:
            appended = lookup_append(version_root, task, goal, api, selection_root=selection_root)
    item = appended or _catalogue_item(task, selection_root)
    for field, supplied in (
        ("goal", goal), ("api", api), ("successor", successor), ("scoring", scoring), ("version", version),
    ):
        expected = getattr(item, field)
        if field == "version" and fallback_parent and item.parent is not None and supplied == item.parent:
            continue
        if (field in ("goal", "api") or supplied is not None) and supplied != expected:
            raise CapabilityError(f"{task}: incompatible {field} {supplied!r}; expected {expected!r}")
    if fallback_parent:
        if not item.parent:
            raise CapabilityError(f"{task}/{item.version}: no archived parent in this scope")
        if appended is not None:
            raise CapabilityError(f"{task}/{item.version}: parent belongs to a different public scope")
        return replace(item, version=item.parent, parent=None)
    return item


@dataclass(frozen=True, slots=True)
class LoadedCapability:
    capability: Capability
    source: str
    source_path: Path
    route: dict
    dependencies: tuple[str, ...]
    runtime: dict
    evidence: tuple[str, ...]
    original_request: Path
    _assignment: dict
    _native_evidence: dict | None = None


def _selected_source(item: Capability, selection_root: Path | None) -> tuple[Path, Path]:
    default_root = _MANIFESTS[item.task][0] if item.task in _MANIFESTS else SELECTION
    decision_path = (selection_root or default_root).resolve() / item.selection / "decision.json"
    adapter = _adapter(item)
    if adapter is not None:
        return decision_path, adapter.resolve(decision_path, item)
    decision = _json(decision_path)
    chosen = _CATALOG[item.task]
    program = M2 / "frozen/program.py" if item.selection == "m2" else V6_ARM / "frozen/program.py"
    restored = decision_path.with_name("program.py")
    if (
        decision.get("active_version") != chosen.version
        or decision.get("parent") != chosen.parent
        or decision.get("accepted") is not (item.selection == "v6")
        or REPO / decision.get("archive_program", "") != program
        or not restored.is_file()
        or restored.read_bytes() != program.read_bytes()
    ):
        raise CapabilityError(f"{item.task}/{item.version}: rebuilt choice or program differs: {decision_path}")
    archived_choice = (
        M2 / "frozen/decision.json" if item.selection == "m2" else V6_ARM / "frozen/manifest.json"
    )
    if decision.get("decision") != _json(archived_choice):
        raise CapabilityError(f"Independent decision differs from its archived selection: {decision_path}")
    if item.version == "common-parent":
        program = V6 / "blocks/B1/shared/selection/s1-r1/program.py"
    return decision_path, program


def _snapshot_call(
    item: Capability, program: Path, *, execute_to=None, expected=None, assignment=None,
    lock_fd: int | None = None,
) -> dict:
    from geoevo.frozen_run import snapshot_sources

    runtime = _RUNTIMES[item.selection]
    archive = runtime.archive
    config = _json(archive / runtime.config)
    snapshot = (
        snapshot_sources(REPO, archive / runtime.snapshots, config[runtime.modules])
        if runtime.modules is not None else nullcontext(archive / runtime.snapshots)
    )
    try:
        with snapshot as source, tempfile.TemporaryDirectory(prefix="geoevo-capability-") as folder:
            exchange = Path(folder) / "binding.json"
            exchange.write_text(json.dumps({
                "capability": asdict(item), "archive": str(archive), "snapshot": str(source),
                "program": str(program), "output": str(execute_to) if execute_to else None,
                "expected": expected, "requested_assignment": assignment,
            }), encoding="utf-8")
            environment = os.environ.copy()
            environment.pop("EGL_PLATFORM", None)
            environment.update(config["backend_environment"])
            environment["PYTHONDONTWRITEBYTECODE"] = "1"
            environment["PYTHONPATH"] = os.pathsep.join((str(source), str(REPO / "src")))
            # The coordinator keeps the batch lock if its launcher exits before the worker starts.
            completed = subprocess.run(
                [sys.executable, "-IB", str(Path(__file__).resolve()), "_restore", str(exchange)],
                cwd=REPO, env=environment, capture_output=True, text=True, check=False,
                pass_fds=(lock_fd,) if lock_fd is not None else (),
            )
            if completed.returncode:
                detail = completed.stderr.strip() or completed.stdout.strip()
                raise CapabilityError(f"Cannot restore {item.task}/{item.version} from {archive}: {detail}")
            return _json(exchange)
    except OSError as error:
        raise CapabilityError(f"Cannot open runtime for {item.task}/{item.version}: {error}") from error


def _assert_source(path: Path, source: str) -> None:
    if path.read_bytes() != source.encode("utf-8"):
        raise CapabilityError(f"Program bytes differ: {path}")


def _check_original(path: Path, request: ExperimentRequest, source: str) -> None:
    if _json(path) != asdict(request):
        raise CapabilityError(f"Archived host assignment differs: {path}")
    _assert_source(path.with_name("program.py"), source)


def _m2_runtime(archive: Path, item: Capability):
    from geoevo import evaluation, m2, robosuite_bridge

    frozen = evaluation.recover(archive / "frozen")
    artifact = frozen.artifact
    if (
        artifact.version != item.version or artifact.binding_version != item.api
        or frozen.config["goal"] != item.goal
        or robosuite_bridge.TASK.language != item.language
    ):
        raise CapabilityError("M2 artifact and host task differ from the public binding")
    request, source = m2._case(
        "fresh-instance", artifact, frozen.config, seed=frozen.config["frozen_evaluation_seed"],
        partition="final-test",
    )
    original = archive / "final-test/fresh-instance/request.json"
    return request, source, original, {
        "route": asdict(artifact.route),
        "dependencies": [part.version for part in artifact.dependencies],
        "runtime": frozen.runtime,
        "evidence": [str(archive / entry["receipt"]) for entry in frozen.evidence],
    }, frozen


def _v6_runtime(archive: Path, item: Capability, program: Path):
    from geoevo import m3_compare
    from geoevo.capabilities import Route

    config, task = m3_compare._load(archive)
    if (task.GOAL, task.VERSION, task.TASK.language, task.WORKER_MODULE) != (
        item.goal, item.api, item.language, item.worker,
    ):
        raise CapabilityError("v6 task and execution entry differ from the public binding")
    arm = archive / "blocks/B1/A"
    manifest = _json(arm / "frozen/manifest.json")
    if manifest["accepted_finalist"] is not True:
        raise CapabilityError(f"B1/A has no accepted finalist: {arm}")
    block = config["blocks"]["B1"]
    if item.version == "common-parent":
        parent = Route("empty", config["strong_u"])
        source = m3_compare._route_source(task, task.INITIAL_QS, task.INITIAL_US, parent)
        route = asdict(parent)
        selection = archive / "blocks/B1/shared/selection"
        role = "common_parent"
    else:
        if manifest["version"] != item.version:
            raise CapabilityError(f"Wrong v6 B1/A finalist version: {arm}")
        route = manifest["route"]
        source = program.read_text(encoding="utf-8")
        selection = arm / "selection"
        role = "finalist"
    cases = {request.slot: request for request, _ in m3_compare._full_cases(
        config, task, block, "selection", item.version, source, route,
    )}
    evidence = [archive / path for path in manifest["selection_receipts"][role]]
    if set(evidence) != {selection / slot / "receipt.json" for slot in cases} or len(evidence) != len(cases):
        raise CapabilityError(f"Incomplete independent selection for {item.version}: {selection}")
    rows = []
    for path in evidence:
        _check_original(path.with_name("request.json"), cases[path.parent.name], source)
        row = _json(path)
        if not m3_compare._verified(row) or not m3_compare._ok(row) or row["constraints"]:
            raise CapabilityError(f"Missing clean B1/A independent acceptance: {path}")
        rows.append(row)
    if m3_compare._aggregate(rows) != manifest["selection"][role]:
        raise CapabilityError(f"Independent scores differ from the frozen {role} decision")
    if item.version == "common-parent":
        request = cases["s1-r1"]
        original = selection / "s1-r1/request.json"
    else:
        request = next(r for r, _ in m3_compare._full_cases(
            config, task, block, "confirmation", item.version, source, route,
        ) if r.slot == "s1-r1")
        original = arm / "confirmation/s1-r1/request.json"
    return request, source, original, {
        "route": route, "dependencies": config["task_sources"],
        "runtime": _json(archive / "runtime.json"), "evidence": list(map(str, evidence)),
    }, None


def _restore_in_process(exchange: Path) -> None:
    payload = _json(exchange)
    item = Capability(**payload["capability"])
    archive, snapshot, program = (Path(payload[field]) for field in ("archive", "snapshot", "program"))
    sys.path[:0] = [str(snapshot), str(REPO / "src")]
    from geoevo import evaluation, experiments

    evaluation._REPO = REPO
    if not Path(experiments.__file__).resolve().is_relative_to(snapshot):
        raise CapabilityError(f"Did not load the registered experiment coordinator from {snapshot}")
    adapter = _adapter(item)
    if adapter is not None:
        request, source, original, meta, frozen = adapter.restore(archive, item, program)
    elif item.selection == "m2":
        request, source, original, meta, frozen = _m2_runtime(archive, item)
    else:
        request, source, original, meta, frozen = _v6_runtime(archive, item, program)
    _assert_source(program, source)
    _check_original(original, request, source)
    result = {
        "source": source, "original_request": str(original), "assignment": asdict(request), **meta,
    }
    if payload["output"]:
        if payload["expected"] != result:
            raise CapabilityError("The frozen load changed between validation and dispatch")
        output = Path(payload["output"])
        if payload["requested_assignment"] is not None:
            request = experiments.ExperimentRequest(**payload["requested_assignment"])
        if item.selection == "m2":
            result = evaluation.evaluate(frozen, request, output)
        else:
            result = experiments.run(request, source, output, worker_module=item.worker)
    exchange.write_text(json.dumps(result), encoding="utf-8")


def load(
    item: Capability, *, selection_root: Path | None = None, version_root: Path | None = None,
) -> LoadedCapability:
    """Recover complete program bytes and the matching archived runtime in a new process."""
    from geoevo.task_intake import verify_native_result

    if item.selection == BOUNDED_BUTTON_SELECTION:
        from geoevo import frozen_button

        return frozen_button.load(item)
    if item.selection == NATIVE_APPEND_SELECTION and version_root is not None:
        from geoevo import native_promotion

        return native_promotion.load(item, version_root.resolve(), selection_root=selection_root)
    expected = lookup(
        item.task, item.goal, item.api, successor=item.successor,
        version=item.version if item.version != "common-parent" else None,
        fallback_parent=item.version == "common-parent",
        selection_root=selection_root,
        version_root=version_root,
    )
    if item != expected:
        raise CapabilityError(f"Unexpected catalogue binding for {item.task}/{item.version}")
    if version_root is not None:
        from geoevo.frozen_versions import load_append

        if item.selection == APPENDED_SELECTION:
            return load_append(item, version_root, selection_root=selection_root)
    decision, program = _selected_source(item, selection_root)
    restored = _snapshot_call(item, program)
    if item.selection == "v6":
        for receipt in restored["evidence"]:
            verify_native_result(Path(receipt))
    return LoadedCapability(
        item, restored["source"], program, restored["route"], tuple(restored["dependencies"]),
        restored["runtime"], (str(decision), *restored["evidence"]), Path(restored["original_request"]),
        restored["assignment"],
    )


def host_request(loaded: LoadedCapability, profile: str = "known") -> ExperimentRequest:
    """Return the host-only original smoke assignment. Programs receive the public API."""
    from geoevo.experiments import ExperimentRequest

    expected = "known-parent" if loaded.capability.version == "common-parent" else "known"
    if profile != expected:
        raise CapabilityError(
            f"{loaded.capability.task}/{loaded.capability.version}: incompatible host profile "
            f"{profile!r}; expected {expected!r}"
        )
    return ExperimentRequest.from_dict(loaded._assignment)


def make_request(
    loaded: LoadedCapability, request_id: str, *, layout: int, condition: str, entry: str,
) -> ExperimentRequest:
    """Build a host assignment using the capability's supported entry and fixed limits."""
    if loaded.capability.selection == APPENDED_SELECTION:
        raise CapabilityError(f"{loaded.capability.task}: the appended fixture scope has no dispatch authority")
    adapter = _adapter(loaded.capability)
    if adapter is None:
        raise CapabilityError(f"{loaded.capability.task}: use the archived host profile")
    return adapter.request(loaded, request_id, layout, condition, entry)


def register_requests(
    loaded: LoadedCapability, output_root: Path, requests: list[ExperimentRequest],
    *, entry: str, scoring: str,
) -> dict:
    """Freeze the batch of host requests before the first dispatch."""
    from geoevo import frozen_request

    capability = loaded.capability
    if capability.selection == APPENDED_SELECTION:
        raise CapabilityError(f"{capability.task}: the appended fixture scope has no dispatch authority")
    if scoring != capability.scoring:
        raise CapabilityError(
            f"{capability.task}: incompatible scoring {scoring!r}; expected {capability.scoring!r}"
        )
    adapter = _adapter(capability)
    if adapter is None:
        raise CapabilityError(f"{capability.task}: use the archived host profile")
    root = output_root.resolve()
    _require_new_root(root)
    if capability.selection == BOUNDED_BUTTON_SELECTION and root.is_relative_to(adapter.ARCHIVE):
        raise CapabilityError("Choose a host directory outside the historical button archive")
    for request in requests:
        adapter.validate_request(loaded, request, entry)
    return frozen_request.register(root, loaded, requests, entry=entry, scoring=scoring)


def _verifier(loaded: LoadedCapability):
    from functools import partial

    from geoevo.task_intake import verify_native_result

    adapter = _adapter(loaded.capability)
    if loaded.capability.selection in (NATIVE_APPEND_SELECTION, BOUNDED_BUTTON_SELECTION):
        return partial(adapter.verify_result, loaded)
    return adapter.verify_result if adapter is not None else verify_native_result


def _validate_registered(loaded: LoadedCapability, root: Path, request_id: str) -> None:
    from geoevo import frozen_request

    adapter = _adapter(loaded.capability)
    if adapter is None:
        raise CapabilityError(f"{loaded.capability.task}: use the archived host profile")
    entry, request = frozen_request.registered_assignment(root, loaded, request_id)
    adapter.validate_request(loaded, request, entry)


def read_result(
    loaded: LoadedCapability, output_root: Path, *, profile: str = "known",
    request_id: str | None = None,
) -> dict:
    """Read the registered slot and trace its outcome or partial work without dispatching."""
    if loaded.capability.selection == BOUNDED_BUTTON_SELECTION and not (output_root / "host-requests.json").is_file():
        from geoevo import frozen_button

        host_request(loaded, profile)
        return frozen_button.read_result(loaded, output_root, request_id)
    if loaded.capability.selection == NATIVE_APPEND_SELECTION and not (output_root / "host-requests.json").is_file():
        from geoevo import native_promotion

        host_request(loaded, profile)
        return native_promotion.read_confirmation(loaded, output_root, request_id)
    if loaded.capability.selection == APPENDED_SELECTION:
        from geoevo.frozen_versions import read_append

        return read_append(loaded, output_root, profile=profile, request_id=request_id)
    if request_id is not None:
        from geoevo import frozen_request

        _validate_registered(loaded, output_root, request_id)
        return frozen_request.read_result(
            output_root.resolve(), loaded, request_id, verify=_verifier(loaded),
        )

    request = host_request(loaded, profile)
    case = output_root.resolve() / request.slot
    if not case.is_dir():
        raise CapabilityError(f"No invocation for {loaded.capability.version} at {case}")
    request_file, receipt_file = case / "request.json", case / "receipt.json"
    if request_file.exists() or receipt_file.exists():
        _check_original(request_file, request, loaded.source)
    result = {
        "version": request.version, "capability_version": loaded.capability.version,
        "slot": request.slot, "request": str(request_file),
    }
    if not receipt_file.is_file():
        return {
            **result, "state": "awaiting_receipt", "receipt": None,
            "native_runs": [str(path) for path in sorted(case.glob(f"{request.seed:04d}/run-*"))],
        }
    row = _json(receipt_file)
    if (
        not all(row.get(field) == value for field, value in asdict(request).items())
        or row.get("worker_module", "geoevo.experiments") != loaded.capability.worker
    ):
        raise CapabilityError(f"Receipt belongs to a different assignment or worker: {receipt_file}")
    result.update(state=row["status"], receipt=row, receipt_path=str(receipt_file))
    if row["status"] == "completed":
        result.update(_verifier(loaded)(receipt_file, row))
    elif row.get("run_dir"):
        relative = Path(request.slot, f"{request.seed:04d}", row["run_id"])
        if row["run_dir"] != str(relative):
            raise CapabilityError(f"Unexpected partial run reference: {receipt_file}")
        result["partial_native_run"] = str(output_root.resolve() / relative)
    return result


def _require_new_root(output_root: Path) -> None:
    for runtime in _RUNTIMES.values():
        if output_root.is_relative_to(runtime.archive):
            raise CapabilityError(f"Choose an output directory outside the historical archive: {output_root}")


def _dispatch(
    loaded: LoadedCapability, output_root: Path, request: ExperimentRequest | None,
    *, lock_fd: int | None = None,
) -> dict:
    return _snapshot_call(
        loaded.capability, loaded.source_path, execute_to=output_root,
        assignment=asdict(request) if request is not None else None,
        lock_fd=lock_fd,
        expected={
            "source": loaded.source, "original_request": str(loaded.original_request),
            "assignment": loaded._assignment, "route": loaded.route, "runtime": loaded.runtime,
            "dependencies": list(loaded.dependencies), "evidence": list(loaded.evidence[1:]),
        },
    )


def execute(
    loaded: LoadedCapability, output_root: Path, *, profile: str = "known",
    request_id: str | None = None, facility_evidence: Path | None = None, _fixture_launch=None,
) -> dict:
    """Run a host request or return its prior receipt by the registered identity."""
    if loaded.capability.selection == APPENDED_SELECTION:
        raise CapabilityError(f"{loaded.capability.task}: the appended fixture scope has no dispatch authority")
    output_root = output_root.resolve()
    if loaded.capability.selection == BOUNDED_BUTTON_SELECTION:
        adapter = _adapter(loaded.capability)
        if facility_evidence is not None:
            raise CapabilityError("The bounded button has no facility recovery allowance")
        if output_root in (adapter.ARCHIVE, adapter.ARCHIVE / "confirmation"):
            return read_result(loaded, output_root, profile=profile, request_id=request_id)["receipt"]
        if request_id is None or not (output_root / "host-requests.json").is_file():
            raise CapabilityError("Register a bounded button host request before dispatch")
        adapter.require_approval(output_root)
    if request_id is not None:
        from geoevo import frozen_request

        _require_new_root(output_root)
        _validate_registered(loaded, output_root, request_id)

        def launch(request, directory, lock_fd):
            if _fixture_launch is not None:
                return _fixture_launch(request, directory)
            if loaded.capability.selection in (NATIVE_APPEND_SELECTION, BOUNDED_BUTTON_SELECTION):
                return _adapter(loaded.capability).execute_request(loaded, request, directory, lock_fd)
            return _dispatch(loaded, directory, request, lock_fd=lock_fd)

        return frozen_request.execute(
            output_root, loaded, request_id, launch, verify=_verifier(loaded),
            facility_evidence=facility_evidence, fixture=_fixture_launch is not None,
        )

    if facility_evidence is not None or _fixture_launch is not None:
        raise CapabilityError("Recovery and fixture dispatch require a registered request identity")
    archived_profile = _adapter(loaded.capability) is None
    if archived_profile:
        _require_new_root(output_root)
    request = host_request(loaded, profile)
    if (output_root / request.slot).exists():
        result = read_result(loaded, output_root, profile=profile)
        if result["receipt"] is None:
            raise CapabilityError(f"Slot {request.slot} is awaiting its existing receipt at {output_root}")
        return result["receipt"]
    if not archived_profile:
        raise CapabilityError(f"{loaded.capability.task}: register a host request before dispatch")
    # Inside a managed batch the scheduler owns the reservation for this exact attempt.
    from geoevo import open_budget

    for directory in (output_root, *output_root.parents):
        registration = directory / open_budget.CONFIG
        if registration.is_file():
            open_budget.require_open(directory)
            if _json(registration).get("test_only"):
                raise CapabilityError(f"Physical execution is unavailable in a fixture batch: {directory}")
            if not open_budget.registered(directory, output_root / request.slot):
                raise CapabilityError(f"Missing physical reservation for {request.slot} in {directory}")
            break
    _dispatch(loaded, output_root, None)
    return read_result(loaded, output_root, profile=profile)["receipt"]


def load_fixture_selection(comparison_root: Path, block: str, arm: str) -> dict:
    """Read the result of a fixture-only selection through the frozen source checks."""
    from geoevo import frozen_run, open_actor

    root = comparison_root.resolve()
    config = _json(root / "registration.json")
    qualification = _json(root / "task-acceptance.json")
    if (
        qualification.get("test_only") is not True
        or config["actor"]["backend"] not in (open_actor.OFFLINE, open_actor.FIXTURE)
        or block not in config["blocks"] or arm not in ("A", "B", "C")
    ):
        raise CapabilityError(f"No registered fixture selection for {block}/{arm}: {root}")
    if frozen_run.restore(root):
        raise CapabilityError(f"Cannot restore fixture comparison runtime: {root}")
    frozen = root / "blocks" / block / arm / "frozen"
    manifest = _json(frozen / "manifest.json")
    source_file = frozen / "program.py"
    source = source_file.read_text(encoding="utf-8")
    tested = root / manifest["tested_source"]
    receipt = tested.with_name("receipt.json")
    role = arm if manifest["accepted_finalist"] else "shared"
    if (
        not tested.resolve().is_relative_to(root / "blocks" / block / role / "selection")
        or _json(receipt).get("version") != manifest["version"]
    ):
        raise CapabilityError(f"Frozen fixture program lacks its registered selected receipt: {frozen}")
    _assert_source(tested, source)
    return {
        "version": manifest["version"], "accepted_finalist": manifest["accepted_finalist"],
        "source": source, "source_path": str(source_file), "selection_receipt": str(receipt),
        "evidence_grade": "synthetic_fixture", "executable": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("query", "load", "register", "run", "result"))
    parser.add_argument("--task", required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--api", required=True)
    parser.add_argument("--version")
    parser.add_argument("--successor")
    parser.add_argument("--scoring")
    parser.add_argument("--condition", help="Physical condition for a native append scope")
    parser.add_argument("--fallback-parent", action="store_true")
    parser.add_argument("--selection-root", type=Path)
    parser.add_argument("--version-root", type=Path, help="Read an independently decided append registration")
    parser.add_argument("--profile", default="known")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--entry", help="Host entry to freeze in a registration")
    parser.add_argument("--request-spec", type=Path, help="JSON list of request_id, layout and condition")
    parser.add_argument("--request-id", help="Read or execute this identity in the batch root")
    parser.add_argument("--facility-evidence", type=Path, help="Disposition for the original attempt")
    args = parser.parse_args()
    if args.action in ("register", "run", "result") and args.output_root is None:
        parser.error("--output-root is required for register/run/result")
    if args.action == "register" and not (args.entry and args.request_spec and args.scoring):
        parser.error("--entry, --request-spec and --scoring are required for register")
    if args.facility_evidence is not None and (args.action != "run" or args.request_id is None):
        parser.error("--facility-evidence requires run with --request-id")
    try:
        capability = lookup(
            args.task, args.goal, args.api, version=args.version, successor=args.successor,
            scoring=args.scoring, fallback_parent=args.fallback_parent, selection_root=args.selection_root,
            version_root=args.version_root, condition=args.condition,
        )
        data = asdict(capability)
        if args.action != "query":
            loaded = load(capability, selection_root=args.selection_root, version_root=args.version_root)
            if args.action == "load":
                data.update(
                    source_path=str(loaded.source_path), route=loaded.route,
                    dependencies=loaded.dependencies, runtime=loaded.runtime, evidence=loaded.evidence,
                )
            elif args.action == "register":
                requests = [
                    make_request(loaded, entry=args.entry, **spec) for spec in _json(args.request_spec)
                ]
                data = register_requests(loaded, args.output_root, requests, entry=args.entry, scoring=args.scoring)
            else:
                if args.action == "run":
                    execute(
                        loaded, args.output_root, profile=args.profile, request_id=args.request_id,
                        facility_evidence=args.facility_evidence,
                    )
                data = read_result(loaded, args.output_root, profile=args.profile, request_id=args.request_id)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "_restore":
        try:
            _restore_in_process(Path(sys.argv[2]))
        except (CapabilityError, OSError, ValueError, KeyError) as error:
            raise SystemExit(str(error)) from error
    else:
        main()
