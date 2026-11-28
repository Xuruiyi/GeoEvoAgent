"""Sweep the actual public egress compiler's targets without integrating dynamics."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco

from cap_harness.artifacts import atomic_json
from geoevo import gate_access_geometry as parent
from geoevo import gate_egress_policy as policy
from geoevo.m3_supplement import read

CONFIG = Path("configs/geoevo/gate-egress-program.json")
REVIEW = Path("outputs/gate-access-review/approach-geometry-75.json")


def public(source):
    ns = {}
    prefix = source[:source.index("\nresult = {")]
    exec(compile(prefix, "<frozen-egress-public>", "exec"), ns)
    return SimpleNamespace(**ns)


class EgressSweep(parent.PathSweep):
    def __init__(self, *args, compiled, measured):
        self.compiled = compiled
        self.measured = measured
        super().__init__(*args)
        self.turned = True

    def _bind(self):
        self.public = self.compiled
        return super()._bind()

    def _segment(self, phase, name, direction, xyz, turned, travel):
        if phase == "stage":
            self.high = xyz[2]
        if self.measured and phase in ("unload", "lift"):
            xyz = self.withdrawal[phase == "lift"]
        row, travel = super()._segment(phase, name, direction, xyz, turned, travel)
        if self.measured and phase == "push":
            site = self.data.site(self.gripper.important_sites["grip_site"])
            base = self.data.body("robot0_base")
            achieved = base.xmat.reshape(3, 3).T @ (site.xpos - base.xpos)
            self.withdrawal = self.public.unload_targets(achieved, direction, self.high)
        return row, travel


def sweep(sources, seeds, *, measured):
    programs = {direction: public(source) for direction, source in sources.items()}
    rows = []
    for seed in seeds:
        for condition in parent.frozen_task.CONDITIONS:
            model, data, robot, gripper = parent._scene(seed, condition)
            size = parent.frozen_task.CAMERA_SIZE
            with mujoco.Renderer(model, size, size) as renderer:
                for direction, program in programs.items():
                    for saturated in (False, True):
                        path = EgressSweep(model, data, robot, gripper, renderer, condition,
                                           parent.CLOSED_FINGER_M, saturated, compiled=program, measured=measured)
                        red = path.stroke("handle", direction)
                        yellow = path.stroke("release", 1)
                        rows.append({
                            "seed": seed, "condition": condition, "direction": direction,
                            "interpolation": path.interpolation, "initial_rgbd_base_m": path.origins,
                            "handle": red, "release": yellow,
                            "passed": red["admitted"] and yellow["admitted"],
                            "minimum_gap_m": min(
                                segment["minimum_positive_non_target_gap_m"]
                                for stroke in (red, yellow) for segment in stroke["segments"]
                            ),
                        })
    return rows


def project(row):
    slim = {key: row[key] for key in ("seed", "condition", "direction", "interpolation")}
    slim.update(wrist_deg=policy.WRIST_DEGREES, partial_lift=True)
    for name in ("handle", "release"):
        stroke = row[name]
        segments = stroke["segments"]
        slim[name] = {
            "passed": stroke["admitted"], "stroke_m": stroke["geometric_slide_m"],
            "rebind_m": stroke["directed_rebind_m"], "chute_readout_m": stroke["chute_readout_m"],
            "minimum_gap_m": min(part["minimum_positive_non_target_gap_m"] for part in segments),
            "intersections": [part["phase"] for part in segments
                              if part["intersections"] or part["target_palm_contacts"]],
        }
    return slim


def report(config=CONFIG, source_paths=None):
    plan = read(config)
    sources = {
        direction: policy.source_for("empty", control, entry_check=True)
        for direction, control in ((1, "forward_first"), (-1, "back_first"))
    } if source_paths is None else {
        direction: path.read_text() for direction, path in zip((1, -1), source_paths, strict=True)
    }
    for module in (parent.frozen_task, parent.frozen_approach, parent.policy):
        path = Path("outputs/gate-access-program/g/development-entry/frozen-source") / f"{module.__name__}.py"
        if path.read_bytes() != Path(module.__file__).read_bytes():
            raise ValueError(f"Fixture or compiler parent changed: {module.__name__}")
    old = sweep(sources, (*parent.DIAGNOSTIC_SEEDS, *parent.ENTRY_SEEDS), measured=False)
    reviewed = [project(row) for row in old]
    prior = read(REVIEW)
    matched = len(reviewed) == len(prior) and all(
        {k: value for k, value in new.items() if k not in ("handle", "release")}
        == {k: value for k, value in known.items() if k not in ("handle", "release")}
        and all(
            abs(new[handle][key] - known[handle][key]) <= 1e-10
            if isinstance(known[handle][key], float) else new[handle][key] == known[handle][key]
            for handle in ("handle", "release") for key in known[handle]
        )
        for new, known in zip(reviewed, prior, strict=True)
    )
    # Only entrance paths affect the first gate. Later stages add physical settings/recovery.
    fresh = sweep(sources, plan["layout_partitions"]["entry"], measured=True)
    return {
        "passed": matched and all(row["passed"] for row in fresh),
        "physical_launches": 0,
        "method": "MJCF forward kinematics and calibrated RGB-D. No time integration. "
                  "New layouts withdraw from the attained FK pose; sliders move by constructed geometry.",
        "review_reproduced": matched, "review_rows": reviewed,
        "review_minimum_gap_m": min(row["minimum_gap_m"] for row in old),
        "new_minimum_gap_m": min(row["minimum_gap_m"] for row in fresh),
        "rows": fresh,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--source", type=Path, nargs=2, metavar=("FORWARD", "BACK"))
    parser.add_argument("--report-file", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.config, args.source)
    atomic_json(args.report_file, result)
    print(json.dumps({key: value for key, value in result.items() if key not in ("rows", "review_rows")}, indent=2))


if __name__ == "__main__":
    main()
