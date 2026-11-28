"""Bind frozen work orders and read their original native receipts offline."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

from geoevo import frozen_capability
from geoevo.experiments import ExperimentRequest
from geoevo.m3_supplement import read
from geoevo.task_intake import workorder_request
from geoevo.workorder import bind_workorder

REPOSITORY = Path(__file__).resolve().parents[2]
ALIGNMENT_ARCHIVE = REPOSITORY / "outputs/alignment-v3/p0-v3"
RETAINER_ARCHIVE = REPOSITORY / "outputs/retainer-capability-delivery"
ALIGNMENT_WORKER = "geoevo.alignment_task"
RETAINER_WORKER = "geoevo.retainer_task"
ALIGNMENT_SAMPLE = "52025-yaw-C-C"
RETAINER_SAMPLE = "known-retained"
ALIGNMENT_GOALS = ("alignment_position", "alignment_yaw")
ALIGNMENT_PATHS = {"frozen_program", "native_program_result", "pair", "program", "receipt", "run", "trace"}


def _load_retainer() -> frozen_capability.LoadedCapability:
    selection = frozen_capability.lookup(
        "retainer", "unload_carrier_pick_place", "sliding-retainer-pick-place-v1",
        version="retainer-public-v4-empty-feedback", scoring="retainer-host-v4",
    )
    return frozen_capability.load(selection)


def _alignment_sample() -> tuple[Path, Path, dict, dict, str]:
    stage = ALIGNMENT_ARCHIVE / "p0-target"
    output = subprocess.check_output(
        [sys.executable, "-m", "geoevo.alignment_study", "--archive", str(ALIGNMENT_ARCHIVE),
         "report", stage.name], cwd=REPOSITORY, text=True,
    )
    report, original = json.loads(output), read(stage / "report.json")

    def without_paths(report):
        return {**report, "slots": [
            {key: value for key, value in row.items() if key not in ALIGNMENT_PATHS}
            for row in report["slots"]
        ]}

    if without_paths(report) != without_paths(original):
        raise ValueError("The frozen alignment scorer disagrees with the original target report")
    score = next(row for row in report["slots"] if row["slot"] == ALIGNMENT_SAMPLE)
    receipt = Path(score["receipt"])
    row = read(receipt)
    program = ALIGNMENT_ARCHIVE / "programs/C.py"
    if not score["verified"] or not score["success"] or row["actual_u"] != "C":
        raise ValueError("The registered alignment C example has no verified compliant terminal")
    return receipt, program, read(Path(score["pair"])), score, read(ALIGNMENT_ARCHIVE / "registration.json")["scoring"]


def _retainer_sample(request_id: str) -> tuple[Path, Path, dict, dict, str]:
    loaded = _load_retainer()
    score = frozen_capability.read_result(loaded, RETAINER_ARCHIVE, request_id=request_id)
    original = read(RETAINER_ARCHIVE / "native-report.json")["panel"]["slots"][request_id]
    if (score["state"] != "completed" or score["receipt"]["run_id"] != original["run_id"]
            or score["scoring_version"] != original["scoring_version"]
            or score["retainer_evidence"] != original["retainer_evidence"]):
        raise ValueError("The frozen retainer scorer disagrees with the original closure report")
    return (Path(score["receipt_path"]), loaded.source_path, read(Path(score["host_evaluation_file"])),
            score, score["scoring_version"])


def readback(task: str, *, retainer_request: str = RETAINER_SAMPLE) -> dict:
    """Use the original consumers first, then project the same run into one contract."""
    from geoevo.workorder_events import project_alignment, project_retainer

    if task == "alignment":
        receipt, program, pair, score, scorer = _alignment_sample()
        projector = project_alignment
    elif task == "retainer":
        receipt, program, pair, score, scorer = _retainer_sample(retainer_request)
        projector = project_retainer
    else:
        raise ValueError(f"Unknown frozen work order family: {task}")
    row = read(receipt)
    original = read(receipt.with_name("request.json"))
    worker = row["worker_module"]
    order = bind_workorder(worker, original["goal"])
    request = workorder_request(worker, order, **original)
    if {k: v for k, v in request.to_dict().items() if k != "workorder"} != original:
        raise ValueError("Work order binding changed the original native assignment")
    run = receipt.parent.parent / row["run_dir"]
    native_program = run / "source/program.py"
    frozen_source = program.read_bytes()
    if (pair["planned"] != original or pair["run_id"] != row["run_id"]
            or any(path.read_bytes() != frozen_source for path in (
                receipt.with_name("program.py"), native_program,
            ))):
        raise ValueError("The source, assignment or terminal does not belong to the frozen request")
    return {
        "evidence_class": "historical_native",
        "original": {
            "worker": worker, "request": str(receipt.with_name("request.json")),
            "receipt": str(receipt), "frozen_program": str(program), "executed_program": str(native_program),
            "pair": str(run / "pair.json"), "outcome": str(run / "outcome.json"),
            "run_id": row["run_id"], "goal": original["goal"], "version": original["version"],
            "scoring": scorer, "score_reproduced": True, "success": row["task_success"],
            "steps": row["steps_executed"], "tool_calls": row["tool_calls"],
        },
        "workorder": order,
        "execution": projector(pair, row, score),
    }


def prepare_frozen_workorder(
    worker: str, workorder: dict, *, slot: str, seed: int, condition: str, partition: str,
) -> tuple[ExperimentRequest, str]:
    """Bind a new structured request and its frozen controller for the ordinary worker."""
    from geoevo import alignment_policy, retainer_policy

    request = workorder_request(
        worker, workorder, slot=slot, seed=seed, condition=condition, partition=partition,
    )
    if worker == ALIGNMENT_WORKER and request.goal in ALIGNMENT_GOALS:
        registration = read(ALIGNMENT_ARCHIVE / "registration.json")
        program = ALIGNMENT_ARCHIVE / "programs/C.py"
        receipt = ALIGNMENT_ARCHIVE / "p0-target" / ALIGNMENT_SAMPLE / "program.py"
        if program.read_bytes() != receipt.read_bytes():
            raise ValueError("Registered alignment C differs from the executed frozen program")
        source = alignment_policy.with_structured_handoff(program.read_text(encoding="utf-8"))
        binding = {"q": "empty", "u": "C", "version": registration["version"], **registration["slot_limits"]}
    elif worker == RETAINER_WORKER:
        loaded = _load_retainer()
        original = frozen_capability.host_request(loaded)
        source = retainer_policy.with_structured_handoff(loaded.source)
        binding = {name: getattr(original, name) for name in ("q", "u", "version", "max_steps", "timeout_s")}
    else:
        raise ValueError(f"The frozen selection does not cover {worker}/{request.goal}")
    return replace(request, **binding), source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("alignment", "retainer"))
    parser.add_argument("--retainer-request", choices=(RETAINER_SAMPLE, "engineering-retained", "engineering-returning"),
                        default=RETAINER_SAMPLE)
    args = parser.parse_args()
    print(json.dumps(readback(args.task, retainer_request=args.retainer_request),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
