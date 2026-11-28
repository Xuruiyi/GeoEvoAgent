"""Replay a registered stop-screen stage with its archived policy and host code."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def replay(source: Path, destination: Path) -> int:
    registration = json.loads((source / "registration.json").read_text(encoding="utf-8"))
    stage = registration["stage"]
    if stage not in {"development-1", "development-2", "confirmation"}:
        raise ValueError(f"Unknown stop-screen stage {stage!r}")
    if not registration["denominator"]:
        raise ValueError("The original stage did not open any requests")

    stage_dir = destination / stage
    stage_dir.mkdir(parents=True)
    for name in ("registration.json", "schedule.json"):
        shutil.copyfile(source / name, stage_dir / name)
    frozen = stage_dir / "frozen_sources"
    shutil.copytree(source / "frozen_sources", frozen)

    package = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="geoevo-stop-replay-") as isolated:
        # The stage runner imports its original worker and launches each slot with python -m.
        archived = Path(isolated) / "geoevo"
        shutil.copytree(frozen, archived)
        for name in ("__init__.py", "batch2_protocol.py", "r1.py"):
            shutil.copyfile(package / name, archived / name)
        command = [
            sys.executable,
            "-m",
            "geoevo.stop_screen",
            "run",
            "--directory",
            str(destination),
            "--stage",
            stage,
        ]
        if "workers" in registration:
            command.extend(("--workers", str(registration["workers"])))
        env = {**os.environ, "PYTHONPATH": isolated}
        return subprocess.run(command, env=env, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="original stage directory")
    parser.add_argument("--output-root", type=Path, required=True, help="new campaign directory")
    args = parser.parse_args()
    return replay(args.source.resolve(), args.output_root.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
