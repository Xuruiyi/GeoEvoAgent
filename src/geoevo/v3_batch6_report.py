"""Recompute the sixth-batch ledger from the original registered native identities."""

import argparse
import json
from pathlib import Path

from geoevo.v3_batch5_report import reconcile

BATCH = Path("outputs/v3-batch6")
BRANCHES = {"retainer-development": 32, "retainer-short": 8, "retainer-qualification": 40,
            "p1": 258, "button-development": 8, "button": 28, "reference": 6, "promotion": 14,
            "d1": 8, "d0": 1308}
LIMITS = {"physical_launches": 1710, "control_steps": 1_859_400, "worker_seconds": 356_940,
          "experiment_actor_entries": 104, "input": 5_200_000, "output": 1_040_000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=BATCH)
    parser.add_argument("--registration", nargs=2, action="append", default=[], metavar=("BRANCH", "ARCHIVE"))
    args = parser.parse_args()
    entries = [(branch, Path(archive)) for branch, archive in args.registration]
    report = reconcile(entries, batch=args.batch, branches=BRANCHES, base_limits=LIMITS)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
