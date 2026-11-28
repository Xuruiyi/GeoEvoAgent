"""Audit local route evidence and prepare the batch-eight D1 and D0 mother plans."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

from geoevo import open_actor_provider, v3_batch7_downstream
from geoevo.alignment_study import freeze_json
from geoevo.m3_supplement import read
from geoevo.retainer_backend_audit import _permissions
from geoevo.v3_batch4_downstream import provider_review

BATCH = Path("outputs/v3-batch8")
PRIOR = Path("outputs/v3-batch7")
P1_PLAN = Path("outputs/v3-batch6/retainer-p1-plan.json")
SUBMISSION_LIMIT = open_actor_provider.VALIDATION_SUBMISSION_LIMITS
VALIDATION_LIMIT = open_actor_provider.VALIDATION_LIMITS


def _local_tcp():
    listeners = {}
    for family in ("tcp", "tcp6"):
        try:
            sockets = Path(f"/proc/net/{family}").read_text(encoding="utf-8").splitlines()[1:]
        except OSError:
            listeners[family] = None
        else:
            listeners[family] = sorted({int(row.split()[1].split(":")[-1], 16)
                                        for row in sockets if row.split()[3] == "0A"})
    return listeners


def audit_local(output):
    """Inventory the current host and archived provider contract without opening a connection."""
    workspace_models = Path(__file__).resolve().parents[3] / "models"
    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    result = {
        "registered_route": provider_review(),
        "host_configuration": _permissions(),
        "extra_local_server_commands_available": {
            name: bool(shutil.which(name)) for name in ("llama-cli", "llama", "local-ai", "koboldcpp")
        },
        "tcp_listeners_in_current_namespace": _local_tcp(),
        "cached_model_catalogue": sorted(path.name for path in cache.glob("models--*")),
        "workspace_model_directory": str(workspace_models),
        "workspace_model_entries": sorted(path.name for path in workspace_models.glob("*")),
        "submission_limits": SUBMISSION_LIMIT,
        "total_validation_limits": VALIDATION_LIMIT,
        "required_capabilities": list(open_actor_provider.REQUIRED_CAPABILITIES),
        "live_submissions": 0,
        "live_usage": dict.fromkeys(VALIDATION_LIMIT, 0),
        "external_probes": 0,
    }
    freeze_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--audit-local", action="store_true")
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--partitions", type=Path, default=BATCH / "layout-exclusions.json")
    parser.add_argument("--p1", type=Path, default=BATCH / "p1")
    parser.add_argument("--p1-plan", type=Path, default=P1_PLAN)
    parser.add_argument("--version-root", type=Path, default=PRIOR / "retained-routes")
    parser.add_argument("--support", type=Path)
    parser.add_argument("--reference", type=Path, action="append", default=[])
    parser.add_argument("--source-block")
    parser.add_argument("--route", type=Path)
    parser.add_argument("--provider-audit", type=Path)
    args = parser.parse_args()
    if args.audit_local:
        result = audit_local(args.output_root / "local-route-audit.json")
    else:
        if args.parent is None:
            parser.error("--parent is required to prepare the D1 and D0 plans")
        if args.provider_audit is not None:
            read(args.provider_audit)
        result = v3_batch7_downstream.prepare(
            args.output_root, args.parent, args.partitions, args.p1, version_root=args.version_root,
            support=args.support, source_block=args.source_block, references=args.reference, route=args.route,
            batch_root=BATCH, provider_audit=args.provider_audit, p1_plan=args.p1_plan,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
