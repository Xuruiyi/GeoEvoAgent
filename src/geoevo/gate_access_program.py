"""Dispatch and reconcile the authorized gate-access panels."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import subprocess

from geoevo import open_budget
from geoevo.decision_window_program import receipt_index, run_admitted
from geoevo.m3_supplement import read, register, write_frozen
from geoevo.open_pilot import _stage_lock
from geoevo.retainer_backend_audit import _permissions

ROOT = Path("outputs/gate-access-program")
CONFIG = Path("configs/geoevo/gate-access-program.json")
OLD = Path("outputs/decision-window-program")
JOURNALS = Path("outputs/retainer-pilot/backend")


def _freeze(path: Path, data: dict | list) -> None:
    write_frozen(path, (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode())


def initialize(root: Path, config_path: Path = CONFIG) -> dict:
    config = read(config_path)
    parent = read(Path(config["parent_budget"]))
    if parent["status"] != "closed" or any(parent[key] for key in (
        "inflight_attempts", "unresolved_attempts", "facility_recovery_pending",
    )):
        raise ValueError("Previous batch still has unresolved commitments")
    limits = config["limits"]
    for key in ("experiment_actor_entries", "input", "output"):
        if sum(group[key] for group in config["model_allocation"].values()) != limits[key]:
            raise ValueError(f"Experiment model allocations disagree for {key}")
    partitions = config["gate_partitions"]
    all_seeds = [seed for seeds in partitions.values() for seed in seeds]
    if len(set(all_seeds)) != len(all_seeds) or set(all_seeds).intersection(config["f_seen_layouts"]):
        raise ValueError("Gate partitions must be disjoint from each other and F")
    with _stage_lock(root):
        open_budget.initialize(root, config_path)
        open_budget.check_seeds(root, (*all_seeds, *config["f_seen_layouts"]))
    return status(root)


def status(root: Path) -> dict:
    physical = open_budget.inspect(root)
    accounted = set(physical["cases"])
    observed = {
        path.parent.relative_to(root).as_posix()
        for package in ("f", "g")
        for marker in ("request.json", "receipt.json", "worker.stdout")
        for path in (root / package).rglob(marker)
        if "frozen-source" not in path.parts
    }
    observed.update(
        path.parent.parent.relative_to(root).as_posix()
        for package in ("f", "g")
        for path in (root / package).rglob("run-*")
        if path.is_dir()
    )
    if extra := observed - accounted:
        raise ValueError(f"Reconcile unjournaled evidence before continuing: {sorted(extra)}")
    return physical


def check_backend(root: Path) -> dict:
    """Compare the registered route and local capability basis without an experiment entry."""
    report_path = root / "j/report.json"
    if report_path.is_file():
        return read(report_path)
    prior = read(OLD / "c/backend-recheck.json")
    old_capability = read(JOURNALS / "capability.json")
    config = read(Path("configs/geoevo/open-actor.json"))
    version = subprocess.run(["codex", "--version"], capture_output=True, text=True, timeout=15, check=True)
    login = subprocess.run(["codex", "login", "status"], capture_output=True, text=True, timeout=15, check=False)
    login_text = (login.stdout + login.stderr).lower()
    login_type = next((label for label, marker in (
        ("ChatGPT", "logged in using chatgpt"), ("API key", "logged in using an api key"),
    ) if login.returncode == 0 and marker in login_text), "unknown")
    permissions = _permissions()
    prior_permissions = old_capability["permissions"]
    channels = (
        "codex_model_provider_config_checked", "codex_explicit_model_provider",
        "codex_custom_model_provider_registered", "provider_environment_presence",
    )
    route = {
        "backend": config["backend"], "model": config["model"], "reasoning_effort": config["reasoning_effort"],
        "timeout_s": config["timeout_s"],
        "application_payload_bytes": {"input": config["max_input_bytes"], "output": config["max_output_bytes"]},
    }
    local = {
        "cli_version": version.stdout.strip(), "login_type": login_type,
        "permissions": {key: permissions[key] for key in channels}, "registered_route": route,
    }
    same = {
        "cli_version_matches": local["cli_version"] == prior["cli_version"],
        "login_category_matches": login_type == prior["login_type"],
        "provider_configuration_matches": all(permissions[key] == prior_permissions[key] for key in channels),
        "registered_route_matches": route == prior["registered_route"],
    }
    for panel in ("probes", "learning"):
        journal = read(JOURNALS / panel / "held-live/dispatch-ready.json")
        if journal["status"] != "blocked" or journal["dispatches"]:
            raise ValueError(f"Reconcile existing experimental {panel} dispatches")
    result = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Check for a changed capability of the existing authorized experiment backend.",
        "status": "held_backend_bound_unavailable" if all(same.values()) else "held_capability_change_unverified",
        "old_basis": str(OLD / "c/backend-recheck.json"), "old_report": str(OLD / "c/report.json"),
        "local": local, "same_capability_basis_as_prior": same,
        "backend_contract": prior["backend_contract"] if all(same.values()) else None,
        "registered_denominator": 2, "started": 0, "valid_terminal": 0, "not_started": 2,
        "inflight": 0, "unknown": 0, "physical_launches": 0, "real_actor_entries": 0,
        "real_model_usage": {"input": 0, "output": 0}, "native_receipts": [],
    }
    _freeze(report_path, result)
    return result


def advance_f(root: Path, *, one_slot: bool) -> dict:
    from geoevo import gate_access_f

    panel = root / "f"
    initial = status(root)
    prior_slots = set(initial["cases"])
    for _ in range(1 if one_slot else 4):
        slot = gate_access_f.next_slot(panel)
        if slot is None:
            break
        if f"f/{slot}" in prior_slots and initial["cases"][f"f/{slot}"]["state"] != "unsubmitted":
            raise ValueError(f"Reconcile prior submission {slot}")
        run_admitted(
            root, "f_baseline", [panel / slot], lambda path: gate_access_f.execute_registered(panel, path.name),
        )
    return status(root)


def run_g_entry(root: Path, config_path: Path, *, diagnostic: int | None = None) -> dict:
    from geoevo.experiments import run

    current = status(root)
    if (root / "budget.json").is_file():
        return current
    decision = read(root / "g/g0/decision.json")
    if decision.get("g1_admitted") is not True:
        raise ValueError("G0 has not admitted the dynamic entry panel")
    config = read(config_path)
    pilot = read(root / open_budget.CONFIG)
    stage = "development-entry"
    basis = "../g0/decision.json"
    allocation, panel = "g_entry", root / "g" / stage
    if diagnostic is not None:
        original = read(panel / "task-quality.json")
        if original["verified"] != 8 or original["disposition"] != "closed_entry_insufficient":
            raise ValueError("Timing diagnosis requires all eight original G1 terminals and its entry decision")
        allocation = "g_diagnostic_recovery"
        panel = root / "g/development-diagnostic" / f"timing-{diagnostic}"
        basis = "../registration.json"
        if config["diagnostic_wave"] != diagnostic or not config["decision_question"]:
            raise ValueError("The diagnostic needs its registered wave and an unresolved decision question")
        if diagnostic == 2:
            from geoevo.gate_access_report import report

            first = report(panel.parent / "timing-1")
            if first["disposition"] != "timing_wave_qualified":
                raise ValueError("The second timing wave needs the matched first-wave pair qualified")
    if decision["version"] != config["version"]:
        raise ValueError("The worker must preserve the physics version used in G0")
    if config["limits"]["max_steps"] != 800 or config["limits"]["timeout_s"] != 200:
        raise ValueError("The entry panels share the original 800-step, 200-second limits")
    expected_seeds = pilot["gate_partitions"]["g_entry"]
    controls = ["forward_first", "back_first"]
    if diagnostic is None:
        expected_count = pilot["physical_allocation"][allocation]
    else:
        waves = read(panel.parent / "registration.json")["waves"]
        wave = next(row for row in waves if row["id"] == diagnostic)
        expected_seeds, expected_count = [wave["layout"]], wave["registered_denominator"]
        controls = [{1: "forward_first", -1: "back_first"}[wave["direction"]]]
    assignment = config["stages"][stage]
    expected_cells = set(product(expected_seeds, ("linked", "reversed")))
    paths = assignment["paths"]
    if (len(assignment["cells"]) != len(expected_cells)
            or {tuple(cell) for cell in assignment["cells"]} != expected_cells
            or len(paths) != len(controls)
            or len({path.get("id") for path in paths}) != len(paths)
            or {tuple(path["args"]) for path in paths} != {("empty", control) for control in controls}
            or not all(path.get("kwargs", {}).get("entry_check") is True for path in paths)):
        raise ValueError("Gate layout, linkages or first directions differ from the registered panel")
    requests = register(config, stage, panel)
    if {row.version for row in requests} != {decision["version"]}:
        raise ValueError("Worker version differs from the geometric evidence")
    if len(requests) != expected_count or sorted({row.seed for row in requests}) != expected_seeds:
        raise ValueError("Entry schedule differs from the registered denominator or partition")
    open_budget.check_seeds(root, (row.seed for row in requests))
    _freeze(panel / "activation.json", {"stage": stage, "allocation": allocation, "basis": basis})
    by_path = {panel / row.slot: row for row in requests}
    accounted = status(root)["cases"]
    for path in by_path:
        record = accounted.get(path.relative_to(root).as_posix())
        if path.exists() and (record is None or record["state"] != "terminal"):
            raise ValueError(f"Reconcile existing gate evidence at {path}")
    remaining = [path for path in by_path if not path.exists()]
    if remaining:
        run_admitted(
            root, allocation, remaining,
            lambda path: run(
                by_path[path], (panel / "frozen-source" / f"{by_path[path].u}.py").read_text(encoding="utf-8"),
                panel, worker_module=config["worker_module"],
            ),
            workers=config["limits"]["workers"],
        )
    return status(root)

def settle(root: Path) -> dict:
    with _stage_lock(root):
        config = read(root / open_budget.CONFIG)
        current = status(root)
        if current["unresolved_attempts"]:
            raise ValueError("Reconcile outstanding physical attempts before closing")
        reports = {
            key: read(root / path)
            for key, path in {
                "F": "f/disposition.json", "G": "g/disposition.json", "J": "j/report.json",
                "learning": "learning/report.json", "M2": "m2/report.json",
            }.items()
        }
        j = reports["J"]
        if j["inflight"] or j["unknown"] or j["real_actor_entries"] or any(j["real_model_usage"].values()):
            raise ValueError("Nonzero or uncertain J activity requires native actor journal reconciliation")
        learning = reports["learning"]
        m2 = reports["M2"]
        if (learning["status"] != "not_activated" or m2["status"] != "regression_trigger_not_met"
                or any(learning[key] for key in ("experiment_actor_entries", "physical_launches", "inflight",
                                                  "unknown", "native_receipts"))
                or any(learning["experiment_model_usage"].values())
                or any(row["started"] or row["valid_terminal"] for row in learning["panels"].values())
                or any(m2[key] for key in ("started", "valid_terminal", "inflight", "unknown", "native_receipts"))):
            raise ValueError("Activated learning or M2 requires additional receipt reconciliation")
        if current["allocations"]["f_baseline"]["launched"] != reports["F"]["started"]:
            raise ValueError("F report and physical journal disagree")
        gate_started = sum(row["launched"] for key, row in current["allocations"].items() if key.startswith("g_"))
        if gate_started != reports["G"]["started"]:
            raise ValueError("G report and physical journal disagree")
        index = receipt_index(root, current)
        for row in index:
            if row["run"]:
                run = root / row["run"]
                row["native_records"] = [
                    str(path.relative_to(root))
                    for name in ("run.json", "trace/events.jsonl", "source/program.py", "source/provenance.json")
                    if (path := run / name).is_file()
                ] + row["native_records"]
                row["native_records"] += [
                    str(path.relative_to(root)) for path in sorted((run / "evaluation").glob("*"))
                    if path.is_file() and str(path.relative_to(root)) not in row["native_records"]
                ]
        usage = dict.fromkeys(config["limits"], 0)
        usage["physical_launches"] = current["physical_launches"]
        remaining = {key: value - usage[key] for key, value in config["project_remaining_at_start"].items()}
        result = {
            **current, "status": "closed", "id": config["id"], "parent_budget": config["parent_budget"],
            "limits": config["limits"], "new_usage": usage, "engineering_subagents": 3,
            "inflight_attempts": 0, "facility_recovery_pending": 0, "probes": 0,
            "project_remaining_at_start": config["project_remaining_at_start"],
            "project_remaining": remaining, "project_remaining_uncommitted": remaining,
            "unused_allocation": {key: value - usage[key] for key, value in config["limits"].items()},
            "model_allocation": {key: {"allocated": group, "actual": dict.fromkeys(group, 0), "remaining": group}
                                 for key, group in config["model_allocation"].items()},
            "receipt_index": "receipt-index.json", "bundles": reports, "sealed": config["sealed"],
        }
        _freeze(root / "receipt-index.json", index)
        _freeze(root / "budget.json", result)
        return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "status", "j-check", "f-next", "f-run", "g-entry", "settle"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--diagnostic", type=int, choices=(1, 2))
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.action == "init":
        result = initialize(root, args.config or CONFIG)
    elif args.action == "j-check":
        result = check_backend(root)
    elif args.action in {"f-next", "f-run"}:
        result = advance_f(root, one_slot=args.action == "f-next")
    elif args.action == "g-entry":
        if args.config is None:
            parser.error("--config is required for g-entry")
        result = run_g_entry(root, args.config, diagnostic=args.diagnostic)
    elif args.action == "settle":
        result = settle(root)
    else:
        result = status(root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
