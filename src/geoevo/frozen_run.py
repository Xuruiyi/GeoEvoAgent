"""Load registered GeoEvo M3 sources in a separate Python process."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

_CHILD = """\
import importlib
import json
from pathlib import Path
import sys

from geoevo import evaluation

archive, scratch, repository = map(Path, sys.argv[1:4])
action, destination, report_module = sys.argv[4:7]
evaluation._REPO = repository
config = json.loads((archive / "registration.json").read_text())
if "active_stage" in config:
    from geoevo import m3_supplement as panel

    stage = config["active_stage"]
    requests = panel.register(config, stage, scratch / "check")
    registered_files = ["registration.json", "schedule.json", "runtime.json"]
    registered_files += [f"frozen-source/{slot.u}.py" for slot in requests]
    registered_files += [f"frozen-source/{module}.py" for module in config["freeze_modules"]]
    for name in dict.fromkeys(registered_files):
        if (archive / name).read_bytes() != (scratch / "check" / name).read_bytes():
            raise ValueError(f"Restored registration differs from archive: {name}")
    if action == "run":
        target = Path(destination) / stage
        target.mkdir(parents=True)
        requests = panel.register(config, stage, target)
        print(json.dumps(panel.execute(config, requests, target), indent=2))
    elif action == "report":
        from cap_harness.artifacts import atomic_json

        atomic_json(Path(destination), importlib.import_module(report_module).report(archive))
elif "geoevo.open_compare" in config["task_sources"]:
    from geoevo import open_compare

    open_compare._load(archive)
else:
    from geoevo import m3_compare

    m3_compare._load(archive)

if action != "report":
    print(f"Frozen source and runtime verified: {archive}")
"""


@contextmanager
def snapshot_sources(repository: Path, snapshots: Path, modules, *, qualified_filenames=True):
    """Materialize the registered package sources without changing the archive."""
    with tempfile.TemporaryDirectory(prefix="geoevo-restore-") as temporary:
        scratch = Path(temporary)
        package = scratch / "geoevo"
        package.mkdir()
        (package / "__init__.py").write_text(
            "from pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n",
            encoding="utf-8",
        )
        if any(module.startswith("cap_harness.") for module in modules):
            # Preserve the package initializers and paths of unarchived runtime dependencies.
            shutil.copytree(repository / "src/cap_harness", scratch / "cap_harness",
                            copy_function=os.symlink, ignore=shutil.ignore_patterns("__pycache__"))
        for module in modules:
            parts = module.split(".")
            if (len(parts) < 2 or parts[0] not in {"geoevo", "cap_harness"}
                    or not all(part.isidentifier() for part in parts)):
                raise ValueError(f"Unsupported archived module name: {module}")
            target = scratch.joinpath(*parts).with_suffix(".py")
            if target.is_symlink():
                target.unlink()
            name = module if qualified_filenames else parts[-1]
            target.write_bytes((snapshots / f"{name}.py").read_bytes())
        yield scratch


def restore(
    archive: Path, output_root: Path | None = None, *, report: tuple[str, Path] | None = None
) -> int:
    """Restore declared source bytes, then check, score offline, or replay a panel."""
    archive = archive.resolve()
    config = json.loads((archive / "registration.json").read_text(encoding="utf-8"))
    if config.get("kind") == "geoevo-alignment-study-v1":
        from geoevo.alignment_study import snapshot_action

        if output_root is not None or report is not None:
            raise ValueError("Use alignment_study run or report for the registered alignment study")
        return snapshot_action(archive, ["report"])
    panel = "active_stage" in config
    modules = config["freeze_modules" if panel else "task_sources"]
    snapshots = archive / ("frozen-source" if panel else "task-sources")
    entry = "geoevo.m3_supplement" if panel else "geoevo.m3_compare"
    if not panel and "geoevo.open_compare" in modules:
        entry = "geoevo.open_compare"
    if entry not in modules:
        raise ValueError("The archive does not contain its execution entry point")
    action, destination, report_module = "check", "", ""
    if report is not None:
        report_module, report_path = report
        if output_root is not None or not panel or report_module not in modules:
            raise ValueError("Offline scoring requires a report module in the physical archive")
        report_path = report_path.resolve()
        if report_path.is_relative_to(archive):
            raise ValueError("Write the offline report outside the original archive")
        action, destination = "report", str(report_path)
    if output_root is not None:
        if not panel:
            raise ValueError("The output-root option replays physical panels only")
        target = output_root.resolve() / config["active_stage"]
        if target.exists() or target.is_relative_to(archive):
            raise ValueError("Use a new stage directory outside the archive for replay")
        action, destination = "run", str(output_root.resolve())

    repository = Path(__file__).resolve().parents[2]
    with snapshot_sources(repository, snapshots, modules) as scratch:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join((str(scratch), str(repository / "src")))
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        return subprocess.run(
            [sys.executable, "-P", "-c", _CHILD, str(archive), str(scratch), str(repository),
             action, destination, report_module],
            cwd=repository,
            env=environment,
            check=False,
        ).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output-root", type=Path, help="Replay a physical panel into a new root")
    args = parser.parse_args()
    return restore(args.archive, args.output_root)


if __name__ == "__main__":
    raise SystemExit(main())
