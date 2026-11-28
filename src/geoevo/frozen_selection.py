"""Rebuild historical frozen-capability decisions without executing episodes."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
from itertools import product
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from cap_harness.artifacts import atomic_json
from geoevo import evaluation, m2, m3_compare, m3_task
from geoevo.capabilities import Route, initial_pool
from geoevo.evaluation import validate
from geoevo.frozen_run import snapshot_sources
from geoevo.h3_archive_evidence import load_native, matching_fields
from geoevo.h3_archive_v6 import _actor, _logical_runtime
from geoevo.learn import fit_router, propose_prompt, revise
from geoevo.m3_report import read, verified_rollout
from geoevo.task_intake import M2_ARCHIVE, check_m2

REPOSITORY = Path(__file__).resolve().parents[2]
DELIVERY = Path("outputs/frozen-capability-delivery/selection")
V6_REGISTRATION = DELIVERY / "v6-registration.json"
V6_ARCHIVE = Path("outputs/m3-admission/comparison")
V6_ARM = Path("blocks/B1/A")
NATIVE_FILES = ("run.json", "outcome.json", "pair.json", "source/program.py", "episode/steps.jsonl")


def _path(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(REPOSITORY) if path.is_relative_to(REPOSITORY) else path)


def _require(condition: bool, description: str) -> None:
    if not condition:
        raise ValueError(description)


def _panel(directory, planned, *, v6: bool = False):
    rows, links, native_rows = [], [], []
    for request, source in planned:
        folder = directory / request.slot
        receipt = folder / "receipt.json"
        files = list(NATIVE_FILES)
        if v6:
            native = load_native(folder)
            row, run, program = native.row, native.run, native.program
            _require(_logical_runtime(native), f"Actual Q/U differs: {folder}")
            native_rows.append(native)
            files.extend(
                (
                    "source/program-result.json",
                    "episode/reset.json",
                    native.pair["public_entry_frames"],
                )
            )
        else:
            row = read(receipt)
            _require(verified_rollout(receipt, row), f"Unverified native terminal: {folder}")
            run = directory / row["run_dir"]
            program = (folder / "program.py").read_bytes()
            _require(
                len((run / "episode/steps.jsonl").read_text().splitlines())
                == row["steps_executed"],
                f"Native steps differ: {run}",
            )
        _require(read(folder / "request.json") == asdict(request), f"Assignment differs: {folder}")
        _require(
            source is not None and program == source.encode(), f"Compiled source differs: {folder}"
        )
        rows.append(row)
        links.append(
            {
                "slot": request.slot,
                "partition": request.partition,
                "version": request.version,
                "status": row["status"],
                "success": row["task_success"],
                "constraints": row["constraints"],
                "steps": row["steps_executed"],
                "actual_q": row["actual_q"],
                "actual_u": row["actual_u"],
                "run_id": row["run_id"],
                "run": _path(run),
                "required_files": [
                    *(
                        _path(folder / name)
                        for name in ("request.json", "program.py", "receipt.json")
                    ),
                    *(_path(run / name) for name in files),
                ],
            }
        )
    _require(
        len({row["run_id"] for row in rows}) == len(rows), f"Reused native run ID: {directory}"
    )
    return rows, links, native_rows


def _destination(directory: Path) -> Path:
    directory = directory.resolve()
    for archive in (M2_ARCHIVE, V6_ARCHIVE):
        _require(
            not directory.is_relative_to(REPOSITORY / archive),
            f"Write outside the original archive: {directory}",
        )
    return directory


def _write(directory, record, archive_program, source):
    directory = _destination(directory)
    program = directory / "program.py"
    _require(
        archive_program.read_bytes() == source.encode(),
        f"Archived active source differs: {archive_program}",
    )
    directory.mkdir(parents=True, exist_ok=True)
    program.write_text(source, encoding="utf-8")
    record.update(
        program=_path(program),
        archive_program=_path(archive_program),
        evidence_grade="historical_native_reconstruction",
        new_simulator_starts=0,
        new_model_submissions=0,
    )
    atomic_json(directory / "decision.json", record)
    return record


def rebuild_m2(directory: Path) -> dict:
    """Fit the original source data and rerun the measured selection and regression gates."""
    archive = REPOSITORY / M2_ARCHIVE
    for name in ("m2", "evaluation", "learn", "capabilities", "slider_program"):
        filename = f"{name}.py"
        _require(
            (REPOSITORY / "src/geoevo" / filename).read_bytes()
            == (archive / "runtime/src/geoevo" / filename).read_bytes(),
            f"Archived M2 selection module differs: {name}",
        )
    config = read(archive / "config.json")
    initial = initial_pool()
    trials, controls = tuple(config["trials"]), tuple(config["controls"])
    seed = config["source_development_seed"]
    source_cases = []
    for q, u in product(trials, controls):
        slot = f"initial-{q}-{u}"
        source_cases.append(
            m2._case(slot, m2._artifact(slot, Route(q, u), initial, config), config, seed=seed)
        )
    shared, source_links, _ = _panel(archive / "development", source_cases)
    initial_fit = fit_router(shared, trials=trials, controls=controls)
    _require(
        json.loads(json.dumps(initial_fit.report())) == read(archive / "initial-router.json"),
        "M2 initial route differs",
    )
    parent = m2._artifact("parent-1", initial_fit.route, initial, config)

    response = archive / "actor-dispatch/response.json"
    origin = archive / "actor-dispatch/origin.json"
    with tempfile.TemporaryDirectory(prefix="geoevo-m2-selection-") as work:
        prompt = propose_prompt(m2.PUBLIC_GOAL, initial, shared)
        _require(prompt == (archive / "actor-prompt.txt").read_text(), "M2 actor prompt differs")
        (Path(work) / "actor-prompt.txt").write_text(prompt, encoding="utf-8")
        raw_source, _ = m2._actor_source(Path(work), response, origin)
    actor = revise(raw_source, parent=initial_fit.route.low)
    candidates = archive / "actor-candidates"
    _require(
        asdict(actor) == read(candidates / "candidate.json"), "M2 actor candidate metadata differs"
    )
    _require(
        (candidates / "candidate.py").read_bytes() == actor.source.encode(),
        "M2 actor source differs",
    )
    pool = (*initial, actor)
    actor_cases = []
    for q in trials:
        slot = f"development-actor-{q}"
        child = m2._artifact(slot, Route(q, actor.version), pool, config, parent=parent.version)
        actor_cases.append(m2._case(slot, child, config, seed=seed))
    extensions, actor_links, _ = _panel(archive / "actor-development", actor_cases)
    candidate_fit = fit_router(extensions, trials=trials, controls=(actor.version,))
    expanded_fit = fit_router(
        shared + extensions, trials=trials, controls=(*controls, actor.version)
    )
    _require(
        read(archive / "updated-router.json")
        == {
            "actor_candidate": json.loads(json.dumps(candidate_fit.report())),
            "expanded_pool": json.loads(json.dumps(expanded_fit.report())),
        },
        "M2 actor route differs",
    )
    candidate = m2._artifact(
        "candidate-1", candidate_fit.route, pool, config, parent=parent.version
    )
    independent, independent_links, _ = _panel(
        archive / "independent",
        m2._gate_cases((parent, candidate), config),
    )
    gate = validate(parent, candidate, independent)
    frozen = archive / "frozen"
    _require(
        gate == read(archive / "decision.json") == read(frozen / "decision.json"), "M2 gate differs"
    )
    active = candidate if gate["accepted"] else parent
    _require(
        json.loads(json.dumps(active.manifest())) == read(frozen / "program.json"),
        "M2 manifest differs",
    )
    evidence = check_m2(archive)
    required_files = [*sorted(frozen.rglob("*")), *sorted((archive / "runtime/src").rglob("*.py"))]
    required_files += [
        archive / name
        for name in (
            "config.json",
            "decision.json",
            "initial-router.json",
            "updated-router.json",
            "actor-prompt.txt",
            "actor-delegation/receipt.json",
            "actor-delegation/response.json",
            "actor-candidates/candidate.json",
            "actor-candidates/candidate.py",
            "final-test/fresh-instance/request.json",
            "final-test/fresh-instance/program.py",
            "final-test/fresh-instance/receipt.json",
        )
    ]
    for item in read(frozen / "evidence.json"):
        required_files.append(archive / item["receipt"])
        if item["run_dir"]:
            required_files.extend(
                archive / item["run_dir"] / name for name in ("pair.json", "outcome.json")
            )
    required_files.extend(Path(evidence["historical_native_run"]) / name for name in NATIVE_FILES)
    return _write(
        directory,
        {
            "case": "m2",
            "active_version": active.version,
            "parent": active.parent,
            "accepted": gate["accepted"],
            "reason": gate["reason"],
            "decision": gate,
            "candidate_route": asdict(candidate.route),
            "development": source_links + actor_links,
            "independent": independent_links,
            "actor": {"raw_response": _path(response), "origin": _path(origin)},
            "runtime": _path(frozen / "runtime.json"),
            "manifest": _path(frozen / "program.json"),
            "request": {**evidence["request"], "scope": "original_evaluation_seen"},
            "confirmation": {"evidence_grade": "historical_native", **evidence},
            "candidate_on_frozen_evaluation": {
                "state": "unknown",
                "reason": "The original frozen evaluation was reserved for the selected version.",
            },
            "required_archive": list(
                dict.fromkeys(
                    [
                        *(
                            _path(path)
                            for path in [*required_files, response, origin]
                            if path.is_file()
                        ),
                        *(
                            path
                            for link in source_links + actor_links + independent_links
                            for path in link["required_files"]
                        ),
                    ]
                )
            ),
        },
        frozen / "program.py",
        active.source,
    )


def _registered_panel(archive, registration, name, planned, *, parent=None):
    slots = registration[name] if parent is None else registration[name][parent]
    directory = (archive / slots[0]).parent
    _require(
        set(slots)
        == {str((directory / request.slot).relative_to(archive)) for request, _ in planned},
        f"v6 {name} requests differ from the preregistration",
    )
    return _panel(directory, planned, v6=True)


def _timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value)


_V6_CHILD = """\
from pathlib import Path
import sys

from geoevo.frozen_selection import _rebuild_v6, _verify_v6_confirmation

action, directory, registration = sys.argv[1:]
if action == "decision":
    _rebuild_v6(Path(directory), Path(registration))
else:
    _verify_v6_confirmation(Path(directory))
"""


def _registered_v6(path: Path) -> dict:
    registration = read(path)
    _require(
        registration["case"] == "v6 B1/A" and registration["archive"] == str(V6_ARCHIVE),
        "Expected preregistered v6 B1/A",
    )
    return registration


def _v6_snapshot(directory: Path, action: str, registration: Path) -> dict:
    directory = _destination(directory)
    registration = REPOSITORY / registration
    archive = REPOSITORY / V6_ARCHIVE
    registered = _registered_v6(registration)
    modules = read(archive / "registration.json")["task_sources"]
    _require(
        all(f"task-sources/{module}.py" in registered["files"] for module in modules),
        "Original v6 task_sources differs from delivery preregistration",
    )
    with snapshot_sources(REPOSITORY, archive / "task-sources", modules) as scratch:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join((str(scratch), str(REPOSITORY / "src")))
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        subprocess.run(
            [sys.executable, "-P", "-c", _V6_CHILD, action, str(directory), str(registration)],
            cwd=REPOSITORY,
            env=environment,
            check=True,
        )
    return read(directory / f"{action}.json")


def rebuild_v6(directory: Path, registration_path: Path = V6_REGISTRATION) -> dict:
    """Recreate the preregistered B1/A path with the archived compiler and router."""
    return _v6_snapshot(directory, "decision", registration_path)


def _rebuild_v6(directory: Path, registration_path: Path) -> dict:
    registration = _registered_v6(registration_path)
    archive = REPOSITORY / V6_ARCHIVE
    _require(
        all((archive / path).is_file() for path in registration["files"]),
        "Missing v6 preregistered input",
    )
    # The archived comparison loader verifies all imported registered source and runtime identities.
    evaluation._REPO = REPOSITORY
    config, _ = m3_compare._load(archive)
    task, block = m3_task, config["blocks"]["B1"]
    qs, us = m3_compare._initial_qs(config, task), task.INITIAL_US
    common, common_links, common_native = _registered_panel(
        archive,
        registration,
        "common",
        m3_compare._pairs(config, task, block, "common", qs, us),
    )
    with tempfile.TemporaryDirectory(prefix="geoevo-v6-selection-") as work:
        scratch = Path(work)
        for name in registration["files"]:
            if name == "registration.json" or name.startswith("actors/"):
                target = scratch / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(archive / name, target)
        q_slot, u_slot = (Path(path).name for path in registration["actors"])
        q_source, q_actor = _actor(scratch / "actors" / q_slot, "B1", "q")
        q_pool = {**qs, q_slot: q_source}
        q_rows, q_links, q_native = _registered_panel(
            archive,
            registration,
            "new_q",
            m3_compare._pairs(config, task, block, "new-q", {q_slot: q_source}, us),
        )
        u_source, u_actor = _actor(scratch / "actors" / u_slot, "B1", "u")
        u_rows, u_links, u_native = _registered_panel(
            archive,
            registration,
            "new_u",
            m3_compare._pairs(config, task, block, "new-u", q_pool, {u_slot: u_source}),
        )
        common_public = m3_compare._public_rows(common_native[0].receipt.parent.parent, common)
        q_public = m3_compare._public_rows(q_native[0].receipt.parent.parent, q_rows)
        checks = (
            (common_public, common, qs, q_source),
            (common_public + q_public, common + q_rows, q_pool, u_source),
        )
        for stage, (public, rows, q_sources, expected) in enumerate(checks):
            _, recovered = m3_compare._proposal(
                scratch, config, task, "B1", "A", stage, public, rows, q_sources, us
            )
            _require(recovered == expected, f"Historical v6 proposal {stage} differs")
        m3_compare._structured_choice(
            scratch,
            config,
            task,
            common,
            q_rows,
            u_rows,
            q_slot,
            q_source,
            u_slot,
            u_source,
        )
        candidate = (scratch / "finalist.py").read_text()
        finalist = read(scratch / "finalist.json")

    dispatch_time = [_timestamp(actor["historical_started_at"]) for actor in (q_actor, u_actor)]
    for cells, at in ((common_native, dispatch_time[0]), (q_native, dispatch_time[1])):
        _require(
            all(_timestamp(read(cell.run / "run.json")["finished_at"]) < at for cell in cells),
            "v6 source evidence postdates its proposal",
        )
    for cells, at in ((q_native, dispatch_time[0]), (u_native, dispatch_time[1])):
        _require(
            all(at < _timestamp(read(cell.run / "run.json")["started_at"]) for cell in cells),
            "v6 proposal postdates its source execution",
        )

    arm = archive / V6_ARM
    _require(finalist == read(arm / "finalist.json"), "Historical v6 finalist routing differs")
    _require(
        candidate.encode() == (arm / "finalist.py").read_bytes(),
        "Historical v6 complete finalist differs",
    )
    parent_route = Route("empty", config["strong_u"])
    parent_source = m3_compare._route_source(task, task.INITIAL_QS, us, parent_route)
    parent, parent_links, parent_native = _registered_panel(
        archive,
        registration,
        "selection",
        m3_compare._full_cases(
            config, task, block, "selection", "common-parent", parent_source, asdict(parent_route)
        ),
        parent="parent",
    )
    chosen, chosen_links, chosen_native = _registered_panel(
        archive,
        registration,
        "selection",
        m3_compare._full_cases(
            config, task, block, "selection", finalist["version"], candidate, finalist["route"]
        ),
        parent="finalist",
    )
    matches = [
        matching_fields(old, new) for old, new in zip(parent_native, chosen_native, strict=True)
    ]
    _require(
        all(all(match.values()) for match in matches),
        "v6 selection entry does not match its control",
    )
    parent_score, score = m3_compare._aggregate(parent), m3_compare._aggregate(chosen)
    accepted = (
        all(m3_compare._verified(row) for row in chosen)
        and all(
            not m3_compare._ok(old) or m3_compare._ok(new)
            for old, new in zip(parent, chosen, strict=True)
        )
        and all(
            bool(new["constraints"]) <= bool(old["constraints"])
            for old, new in zip(parent, chosen, strict=True)
        )
        and m3_compare._aggregate_key(score) < m3_compare._aggregate_key(parent_score)
    )
    manifest = {
        "accepted_finalist": accepted,
        "version": finalist["version"] if accepted else "common-parent",
        "route": finalist["route"] if accepted else asdict(parent_route),
        "selection": {"common_parent": parent_score, "finalist": score},
        "selection_receipts": {
            label: [str(Path(path).relative_to(archive) / "receipt.json") for path in paths]
            for label, paths in (
                ("common_parent", [archive / slot for slot in registration["selection"]["parent"]]),
                ("finalist", [archive / slot for slot in registration["selection"]["finalist"]]),
            )
        },
    }
    _require(
        manifest == read(arm / "frozen/manifest.json"), "Historical v6 acceptance decision differs"
    )
    links = common_links + q_links + u_links + parent_links + chosen_links
    _require(
        len({link["run_id"] for link in links}) == len(links),
        "v6 reused a run across evidence partitions",
    )
    actor_links = {}
    for slot, actor in ((q_slot, q_actor), (u_slot, u_actor)):
        actor_links[slot] = {
            key: _path(archive / "actors" / slot / Path(value).name)
            if key in {"receipt", "response", "candidate", "dispatch", "prompt", "slot"}
            else value
            for key, value in actor.items()
            if key != "historical_usage"
        }
    return _write(
        directory,
        {
            "case": "v6 B1/A",
            "active_version": manifest["version"],
            "parent": "common-parent" if accepted else None,
            "accepted": accepted,
            "reason": "preserved_matched_success_and_constraints_with_strict_aggregate_improvement",
            "decision": manifest,
            "source_registration": _path(registration_path),
            "actors": actor_links,
            "scope": {
                "goal": task.GOAL,
                "language": task.TASK.language,
                "task_version": task.VERSION,
                "successor": "Contact the revealed button after opening the slider, press at least 9 mm, then lift clear with the slider still open.",
                "original_worker": task.WORKER_MODULE,
                "original_host_score": "SliderRevealAndPressButton._check_success",
            },
            "historical_timing": {
                "evidence_grade": "historical_native",
                "observed": [
                    "common source",
                    "one Q proposal",
                    "Q crossing with original U",
                    "one U proposal",
                    "U crossing with original Q and new Q",
                    "independent matched selection",
                ],
                "q_after_new_u_proposed": False,
            },
            "development": common_links + q_links + u_links,
            "independent": {
                "parent": parent_links,
                "finalist": chosen_links,
                "matched_entry": matches,
            },
            "runtime": _path(archive / "runtime.json"),
            "manifest": _path(arm / "frozen/manifest.json"),
            "required_archive": [
                *(_path(archive / path) for path in registration["files"]),
                *(path for link in links for path in link["required_files"]),
            ],
        },
        arm / "frozen/program.py",
        candidate if accepted else parent_source,
    )


def verify_v6_confirmation(directory: Path) -> dict:
    """Read historical confirmation only after the independent decision has been frozen."""
    return _v6_snapshot(directory, "confirmation", V6_REGISTRATION)


def _verify_v6_confirmation(directory: Path) -> dict:
    frozen = read(directory / "decision.json")
    archive = REPOSITORY / V6_ARCHIVE
    arm = archive / V6_ARM
    source_file = directory / "program.py"
    _require(
        frozen["case"] == "v6 B1/A"
        and frozen["decision"] == read(arm / "frozen/manifest.json")
        and source_file.read_bytes() == (arm / "frozen/program.py").read_bytes(),
        "Freeze the independent B1/A decision and complete program before reading confirmation",
    )
    evaluation._REPO = REPOSITORY
    config, _ = m3_compare._load(archive)
    cases = m3_compare._full_cases(
        config,
        m3_task,
        config["blocks"]["B1"],
        "confirmation",
        frozen["active_version"],
        source_file.read_text(),
        frozen["decision"]["route"],
    )
    rows, links, native = _panel(arm / "confirmation", cases, v6=True)
    selected_ids = {
        link["run_id"]
        for link in frozen["independent"]["parent"] + frozen["independent"]["finalist"]
    }
    _require(
        not selected_ids.intersection(row["run_id"] for row in rows),
        "Confirmation shares a selection run",
    )
    aggregate = {
        **m3_compare._aggregate(rows),
        "version": frozen["active_version"],
        "verified": sum(m3_compare._verified(row) for row in rows),
        "receipts": [
            str(V6_ARM / "confirmation" / row["case_id"] / "receipt.json") for row in rows
        ],
    }
    confirmation_index = archive / "blocks/B1/confirm.json"
    _require(
        aggregate == read(confirmation_index)["arms"]["A"],
        "Original v6 confirmation summary differs",
    )
    for link, cell, (request, _) in zip(links, native, cases, strict=True):
        link["host_endpoint"] = cell.pair["host_evaluation"]["final"]
        link["host_request"] = asdict(request)

    reference = REPOSITORY / "outputs/h3-archive-comparison/comparison.json"
    comparison = read(reference)["v6"]["B1"]
    by_stage = {}
    for stage in ("independent_selection", "confirmation"):
        by_stage[stage] = {
            slot: {
                q: {
                    "state": "verified" if cell["verified"] else "unknown",
                    "receipt": cell.get("receipt"),
                    "reason": cell.get("reason"),
                }
                for q, cell in cells.items()
            }
            for slot, cells in comparison[stage]["slots"].items()
        }
    record = {
        "case": "v6 B1/A",
        "active_version": frozen["active_version"],
        "evidence_grade": "historical_native",
        "frozen_selection": _path(directory / "decision.json"),
        "historical_summary": _path(confirmation_index),
        "source_used": _path(source_file),
        "known_seen_slots": links,
        "summary": aggregate,
        "same_new_u_native_controls": by_stage,
        "same_new_u_native_control_audit": _path(reference),
        "parent_on_original_confirmation": {
            "state": "unknown",
            "reason": "No common-parent full program in the registered B1 confirmation arms.",
            "independent_selection": frozen["decision"]["selection"]["common_parent"],
        },
        "required_archive": [
            _path(confirmation_index),
            _path(reference),
            *(path for link in links for path in link["required_files"]),
        ],
        "new_simulator_starts": 0,
        "new_model_submissions": 0,
    }
    atomic_json(directory / "confirmation.json", record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("m2", "v6", "v6-confirmation", "retainer", "retainer-confirmation"))
    parser.add_argument(
        "--output", type=Path, help="Reconstruction or prior frozen decision directory"
    )
    args = parser.parse_args()
    if args.case.startswith("retainer"):
        from geoevo import frozen_retainer

        directory = args.output or frozen_retainer.DECISION.parent
        if args.case == "retainer-confirmation":
            result = frozen_retainer.verify_confirmation(directory)
            result_path = directory / "confirmation.json"
        else:
            result = frozen_retainer.rebuild(directory)
            result_path = directory / "decision.json"
    elif args.case == "v6-confirmation":
        directory = args.output or DELIVERY / "v6"
        result = verify_v6_confirmation(directory)
        result_path = directory / "confirmation.json"
    else:
        directory = args.output or DELIVERY / args.case
        result = rebuild_m2(directory) if args.case == "m2" else rebuild_v6(directory)
        result_path = directory / "decision.json"
    print(f"{result['case']}: {result['active_version']} → {result_path}")


if __name__ == "__main__":
    main()
