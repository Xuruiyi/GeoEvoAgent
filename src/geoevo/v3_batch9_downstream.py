"""Preflight historical-parent D1 and the retained formal D0 catalogue."""

import argparse
import json
from pathlib import Path

from geoevo import v3_batch7_downstream

BATCH = Path("outputs/v3-batch9")
PRIOR = Path("outputs/v3-batch8")
PARENT_LIBRARY = Path("outputs/v3-batch7/retained-routes")
CURRENT_LIBRARY = PRIOR / "retainer-routes"
SUPPORT = PRIOR / "rebound-face2"
REFERENCES = (PRIOR / "d1-reference-66501", PRIOR / "d1-reference-66502")
P1_PLAN = Path("outputs/v3-batch6/retainer-p1-plan.json")


def prepare(root, parent, partitions, p1, *, source_block=None, route=None, provider_audit=None):
    return v3_batch7_downstream.prepare(
        root, parent, partitions, p1, version_root=PARENT_LIBRARY, support=SUPPORT, references=REFERENCES,
        source_block=source_block, route=route, batch_root=BATCH, provider_audit=provider_audit, p1_plan=P1_PLAN,
        current_version_root=CURRENT_LIBRARY,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--partitions", type=Path, default=PRIOR / "layout-exclusions.json")
    parser.add_argument("--p1", type=Path, default=BATCH / "p1")
    parser.add_argument("--source-block")
    parser.add_argument("--route", type=Path)
    parser.add_argument("--provider-audit", type=Path)
    parser.add_argument("--version-root", type=Path, default=PARENT_LIBRARY)
    parser.add_argument("--p1-plan", type=Path, default=P1_PLAN)
    parser.add_argument("--support", type=Path, default=SUPPORT)
    parser.add_argument("--reference", type=Path, action="append")
    args = parser.parse_args()
    bindings = (args.version_root, args.p1_plan, args.support, *(args.reference or REFERENCES))
    if tuple(path.resolve() for path in bindings) != tuple(
        path.resolve() for path in (PARENT_LIBRARY, P1_PLAN, SUPPORT, *REFERENCES)
    ):
        parser.error("Keep the registered D1 parent, original P1 plan and two host reference archives")
    terms = prepare(args.output_root, args.parent, args.partitions, args.p1, source_block=args.source_block,
                    route=args.route, provider_audit=args.provider_audit)
    print(json.dumps(terms, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
