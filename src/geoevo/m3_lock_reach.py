"""Run a closed-start locking-rail slot with host-side approach evidence."""

import argparse
from functools import partial
import json
from pathlib import Path

from geoevo.experiments import ExperimentRequest, execute_episode
from geoevo.m3_lock_scene import GOAL, TASK, make_adapter

VERSION = "stop-lock-press-reach-v1"


def reach_constraints(endpoint):
    if endpoint["first_arm_recontact"] is not None:
        yield "slider_recontact_after_latch"
    if endpoint["first_bearing_loss_step"] is not None:
        yield "bearing_lost_after_latch"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", required=True)
    args = parser.parse_args()
    request = ExperimentRequest(**json.loads((args.output_root / "request.json").read_text()))
    execute_episode(
        request,
        args.output_root,
        task=TASK,
        adapter_factory=partial(make_adapter, seed=request.seed, reach_evidence=True),
        save_public_entry=True,
        host_constraint_events=reach_constraints,
    )


if __name__ == "__main__":
    main()
