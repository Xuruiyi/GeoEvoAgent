"""Restore and replay the archived M2 baseline in an independent Python process."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def _replay(archive: Path, output: Path, repository: Path) -> bool:
    snapshot = archive / "runtime/src"
    sys.path.insert(0, str(snapshot))
    from geoevo import evaluation, experiments, m2

    if Path(experiments.__file__).resolve().parent != snapshot / "geoevo":
        raise ValueError("Frozen replay must load the archived experiment source")

    # The archived evaluator verifies the installed ASPIRE and Robosuite revisions.
    evaluation._REPO = repository
    # The archived experiment coordinator launches its worker with python -m.
    os.environ["PYTHONPATH"] = str(snapshot)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    original = json.loads((archive / "final-test/summary.json").read_text(encoding="utf-8"))
    old_receipt = original["receipt"]
    old_run = archive / "final-test" / old_receipt["run_dir"]
    old_pair = json.loads((old_run / "pair.json").read_text(encoding="utf-8"))
    if old_pair["run_id"] != old_receipt["run_id"] or (
        (archive / "final-test/fresh-instance/program.py").read_bytes()
        != (archive / "frozen/program.py").read_bytes()
    ):
        raise ValueError("The original final-test receipt and frozen source disagree")

    passed = m2.replay(archive, output)
    report_path = output / "summary.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    receipt = report["receipt"]
    comparison_fields = ("version", "seed", "actual_q", "actual_u", "steps_executed", "tool_calls")
    matches_original = all(receipt[field] == old_receipt[field] for field in comparison_fields)
    distinct_run = receipt["run_id"] != old_receipt["run_id"]
    report.update(
        passed=bool(passed and distinct_run and matches_original),
        coordinator_source=str(Path(m2.__file__).resolve()),
        experiment_source=str(Path(experiments.__file__).resolve()),
        interpreter=sys.executable,
        isolated_python=bool(sys.flags.isolated),
        original_final_run_id=old_receipt["run_id"],
        differs_from_original_final_run=distinct_run,
        replay_matches_original_cost_and_route=matches_original,
        source_matches_freeze=True,
    )
    from cap_harness.artifacts import atomic_json

    atomic_json(report_path, report)
    return report["passed"]


def main() -> int:
    """Run the frozen baseline with the version-matched ASPIRE environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    default_archive = Path("outputs/batch2/baseline-m2-parent-1")
    if (Path(__file__).resolve().parent / "frozen").is_dir():
        default_archive = Path(__file__).resolve().parent
    parser.add_argument("--archive", type=Path, default=default_archive)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    archive, output, repository = (
        path.resolve() for path in (args.archive, args.output_root, args.repository)
    )
    if output.is_relative_to(archive):
        parser.error("Choose an output directory outside the original archive")
    if args.worker:
        return 0 if _replay(archive, output, repository) else 1
    if output.exists():
        parser.error("Choose a new output directory for the fresh replay")

    with tempfile.TemporaryDirectory(prefix="geoevo-m2-restore-") as isolated:
        result = subprocess.run(
            [
                sys.executable,
                "-IB",
                str(archive / "replay.py"),
                "--archive",
                str(archive),
                "--output-root",
                str(output),
                "--repository",
                str(repository),
                "--worker",
            ],
            cwd=isolated,
            check=False,
        )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
