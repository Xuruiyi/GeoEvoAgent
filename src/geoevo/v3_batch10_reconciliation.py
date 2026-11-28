"""Reconcile finalized worker faults that occurred before a physical reset."""

from pathlib import Path

from geoevo.m3_supplement import read


def pre_reset_fault(row, config):
    """Verify original identity, known zero steps, and the recorded worker fault."""
    if row["state"] != "unresolved" or row.get("termination") != "worker_error" or not row.get("run"):
        return None
    receipt = Path(row["receipt"])
    run = Path(row["run"])
    manifest = read(run / "run.json")
    outcome = read(run / "outcome.json")
    outer = read(receipt)
    if (manifest["status"] != "finalized" or manifest["run_id"] != outer["run_id"]
            or outer["run_id"] != run.name or outer["worker_module"] != config["worker"]
            or read(receipt.with_name("request.json")) != row["assignment"]
            or any(outer.get(key) != value for key, value in row["assignment"].items())
            or receipt.with_name("program.py").read_bytes() != Path(row["frozen_program"]).read_bytes()
            or outcome["termination_reason"] != "harness_error" or not outcome.get("error")
            or outer["exit_code"] is None or outer["exit_code"] == 0
            or outer["steps_executed"] != 0 or outcome["steps_executed"] != 0
            or (run / "episode/reset.json").exists()):
        return None
    return {"state": "technical_missing", "disposition": "technical_missing", "worker_fault": outcome["error"]}


def reconcile_reference(config, result):
    """Stop a reference when pre-reset loss makes its registered coverage unattainable."""
    if config["role"] != "reference":
        return result
    technical = set()
    for row in result["rows"]:
        slot = row["assignment"]["slot"]
        if fault := pre_reset_fault(row, config):
            result["states"][row["disposition"]] -= 1
            row.update(fault)
            technical.add(slot)
    if not technical:
        return result
    result["states"]["technical_missing"] = len(technical)
    evidence = {}
    for row in result["rows"]:
        key = (row["assignment"]["seed"], row["assignment"]["goal"])
        evidence.setdefault(key, set()).add(row["disposition"])
    can_pass = {"compliant", "not_started", "unresolved", "inflight"}
    if (not result["states"]["inflight"] and not result["states"]["unresolved"]
            and any(not states.intersection(can_pass) for states in evidence.values())):
        result["decision"] = "reference_technical_stop"
    return result
