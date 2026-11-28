"""Bind v6 A-arm donors to their actual actor proposals and historical executions."""

from __future__ import annotations

import ast
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import re

from geoevo import m3_actor
from geoevo.h3_archive_evidence import (
    EVIDENCE_ERRORS,
    compare_actions,
    count,
    load_native,
    matching_fields,
    observation,
    ranking,
    rule_paths,
    summarize,
)
from geoevo.m3_report import read


def _frozen_policy(directory: Path) -> tuple[dict, float, float]:
    """Load the historical compiler with its historical literal tables."""
    policy = directory / "geoevo.m3_task_policy.py"
    tree = ast.parse(policy.read_text())
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom) and node.level == 0
               and node.module.startswith("geoevo.")]

    def constants(path):
        return {node.targets[0].id: node.value for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)}

    namespace = {}
    for node in imports:
        bindings = constants(directory / f"{node.module}.py")
        namespace.update({name.asname or name.name: ast.literal_eval(bindings[name.name]) for name in node.names})
    tree.body = [node for node in tree.body if node not in imports]
    exec(compile(tree, str(policy), "exec"), namespace)
    task = directory / "geoevo.m3_task.py"
    minimum = ast.literal_eval(constants(task)["PRESS_TRAVEL_M"])
    nominal = float(re.search(r'"range": "0 ([0-9.]+)"', task.read_text())[1])
    return namespace, minimum, nominal


def _actor(folder: Path, block: str, kind: str) -> tuple[str, dict]:
    slot, receipt, dispatch = (read(folder / name) for name in ("slot.json", "receipt.json", "dispatch.json"))
    source = m3_actor.source(folder)
    candidate = read(folder / "candidate.json")
    if not (
        source and folder.name == slot["slot"] == dispatch["slot"] == f"{block}-A-{kind}"
        and (slot["block"], slot["arm"], slot["kind"]) == (block, "A", kind)
        and candidate == {"kind": kind, "status": "accepted_for_development"}
        and read(folder / "isolation.json")["valid"] is True
        and receipt["requested_calls"] == receipt["entered_calls"] == receipt["completed_calls"] == 1
        and receipt["raw_response"] == "response.json"
        and len([node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name == kind]) == 1
        and (folder / "candidate.py").read_bytes() == source.encode()
    ):
        raise ValueError(f"Actor response does not bind to historical candidate {folder}")
    return source, {
        **{key: str(folder / name) for key, name in (
            ("receipt", "receipt.json"), ("response", "response.json"), ("candidate", "candidate.py"),
            ("dispatch", "dispatch.json"), ("prompt", "submitted-prompt.txt"), ("slot", "slot.json"),
        )},
        "historical_started_at": dispatch["started_at_utc"],
        "historical_dispatch_id": receipt["dispatch"], "historical_model": receipt["model"],
        "historical_usage": receipt["usage"],
    }


def _prompt_rows(path: str) -> dict:
    packet = Path(path).read_text().split(
        "are unavailable at runtime. Each row is one observed complete-request attempt.\n", 1
    )[1]
    rows, _ = json.JSONDecoder().raw_decode(packet)
    return {(row["group"], row["q"], row["u"]): row for row in rows}


def _logical_runtime(native) -> bool:
    result = read(native.run / "source/program-result.json")["result"]
    row = native.row
    return all(
        (result.get(key) is True) == row[key] for key in ("q_started", "u_started")
    ) and (
        result.get("selected_q") if row["q_started"] else None,
        result.get("selected_u") if row["u_started"] else None,
    ) == (row["actual_q"], row["actual_u"])


def _endpoint(native, minimum: float, nominal: float) -> dict:
    host = native.pair["host_evaluation"]
    end = host["final"]
    endpoint = bool(
        end["slider_open"] and end["slider_contact_steps"] > 0
        and end["first_press_after_open_step"] is not None
        and end["hand_clear"] and not end["button_contact"]
    )
    if not (
        endpoint == host["endpoint_success"]
        and end["button_required_travel_m"] == minimum
        and (end["button_peak_travel_after_open_m"] >= minimum) == (end["first_press_after_open_step"] is not None)
        and (end["first_press_after_open_step"] is None
             or end["first_open_step"] < end["first_press_after_open_step"] <= len(native.steps))
    ):
        raise ValueError(f"Historical host endpoints disagree: {native.run}")
    return {
        **{field: end[field] for field in (
            "slider_open", "slider_travel_m", "slider_contact_steps", "successor_complete",
            "hand_clear", "button_contact", "button_required_travel_m", "button_peak_travel_after_open_m",
            "first_open_step", "first_button_contact_step", "first_press_after_open_step",
        )},
        "public_first_press_visible_travel_m": native.pair["public_policy_diagnostics"].get(
            "first_press_visible_travel_m"
        ),
        "above_nominal_m": max(0.0, end["button_peak_travel_after_open_m"] - nominal),
    }


def _read_cell(folder, registered, expected, minimum, nominal):
    native = load_native(folder)
    row = native.row
    if not all(row[key] == value for key, value in registered.items()):
        raise ValueError(f"Request differs from registered assignment: {folder}")
    if expected is not None and native.program != expected:
        raise ValueError(f"Submitted program differs from expected full source: {folder}")
    cell = observation(native)
    cell.update(endpoint=_endpoint(native, minimum, nominal),
                finished_at=read(native.run / "run.json")["finished_at"])
    if expected is not None and not _logical_runtime(native):
        raise ValueError(f"Native entry or Q/U identity differs: {folder}")
    return cell, native


def _source_panel(spec, root, registered, sources, actors, cache, minimum, nominal):
    panels = {u: {} for u in (spec["old_u"], spec["new_u"])}
    donor = actors[spec["new_u"]]
    try:
        prompt = _prompt_rows(donor["prompt"]) if "prompt" in donor else {}
    except EVIDENCE_ERRORS:
        prompt = {}
    for group, case in spec["source"].items():
        for u, panel in panels.items():
            cells = panel[group] = {}
            for q in spec["q_order"]:
                folder = root / case[u][q]
                cell = {"verified": False, "receipt": str(folder / "receipt.json"), "q": q, "u": u}
                try:
                    expected = sources[q, u]
                    if expected is None:
                        raise ValueError(f"Unavailable actor source required for {q} → {u}")
                    registered_cell = {
                        **registered, "seed": case["seed"], "condition": case["condition"],
                        "partition": "development", "repeat": 1, "slot": folder.name, "q": q, "u": u,
                    }
                    obs, native = _read_cell(folder, registered_cell, expected, minimum, nominal)
                    if (obs["actual_q"], obs["actual_u"]) != (
                        q if obs["q_started"] else None, u if obs["u_started"] else None
                    ):
                        raise ValueError("Actual Q/U differs from the registered source path")
                    if u == spec["old_u"]:
                        submitted = prompt.get((group, q, u), {})
                        agrees = all(submitted.get(field) == native.row[field] for field in (
                            "steps_executed", "response", "task_success", "program_ok", "q_started", "u_started"
                        ))
                        before = ("historical_started_at" in donor and datetime.fromisoformat(obs["finished_at"])
                                  < datetime.fromisoformat(donor["historical_started_at"]))
                        obs.update(in_submitted_u_prompt=agrees, before_u_proposal=before)
                        if "historical_started_at" in donor and (not agrees or not before):
                            raise ValueError(f"Old-U source is absent or later than the submitted U packet: {folder}")
                    cells[q] = obs
                    cache[obs["receipt"]] = native
                except EVIDENCE_ERRORS as error:
                    cells[q] = {**cell, "reason": str(error)}
            known = [cell for cell in cells.values() if cell["verified"]]
            for cell in known:
                others = [other for other in known if other is not cell]
                unmatched = [other["receipt"] for other in others
                             if not all(matching_fields(cache[cell["receipt"]], cache[other["receipt"]]).values())]
                cell.update(entry_compatible=not unmatched, unmatched_source_peers=unmatched)
    return panels


def _aliases(block, comparison_root):
    """Record repeated selection indices from the block and per-arm freeze records."""
    indexes = defaultdict(list)
    for path in [block / "freeze.json", *(block / arm / "frozen/manifest.json" for arm in ("A", "B", "C"))]:
        if not path.is_file():
            continue
        data = read(path)
        by_arm = data.get("arms", {path.parent.parent.name: data})
        for arm, meta in by_arm.items():
            for label, receipts in meta["selection_receipts"].items():
                for receipt in receipts:
                    indexes[str(comparison_root / receipt)].append(f"{path}#{arm}/{label}")
    return {receipt: paths for receipt, paths in indexes.items() if len(paths) > 1}


def _historical(spec, root, registered, sources, cache, minimum, nominal, check):
    stages, historical = {}, {}
    for stage, partition in (("independent_selection", "selection"), ("confirmation", "confirmation")):
        stages[stage], historical[stage] = panel, history = {}, {}
        for slot, seed in spec[stage].items():
            expected_qs = spec["expected_q_at_each_evaluation_slot"]
            condition = spec["source"][slot.split("-")[0]]["condition"]
            assignment = {**registered, "seed": seed, "condition": condition, "partition": partition,
                          "repeat": int(slot[-1]), "slot": slot}
            paths = {path.split("/")[0]: root / path / slot for path in spec["historical_paths_to_check"][stage]}
            history[slot] = indexed = {}
            for arm, folder in paths.items():
                try:
                    cell, native = _read_cell(folder, assignment, None, minimum, nominal)
                    indexed[arm] = cell
                    cache[cell["receipt"]] = native
                    frozen = folder.parents[1] / ("frozen/program.py" if stage == "confirmation" else "finalist.py")
                    if arm != "shared":
                        cell["historical_program"] = str(frozen)
                        cell["matches_historical_program"] = native.program == frozen.read_bytes()
                        if stage == "confirmation":
                            manifest = read(frozen.with_name("manifest.json"))
                            cell["matches_historical_program"] &= native.row["version"] == manifest["version"]
                    else:
                        cell["matches_historical_program"] = native.program == sources["empty", spec["old_u"]]
                except EVIDENCE_ERRORS as error:
                    indexed[arm] = {"verified": False, "receipt": str(folder / "receipt.json"), "reason": str(error)}
            compatible = [cell for cell in indexed.values() if cell.get("verified") and cell["matches_historical_program"]]
            anchor = compatible[0] if compatible else None
            candidates = panel[slot] = {}
            for q in expected_qs:
                u = spec["new_u"]
                expected = sources[q, u]
                support, rejected = [], []
                for cell in indexed.values():
                    reasons = []
                    if not cell.get("verified"):
                        reasons.append(cell["reason"])
                    else:
                        native = cache[cell["receipt"]]
                        if not cell["matches_historical_program"]:
                            reasons.append("historical_frozen_or_finalist_program_mismatch")
                        if cell["planned_q"] != q or cell["actual_q"] not in (q, None):
                            reasons.append("different_q")
                        if cell["planned_u"] != u or cell["actual_u"] not in (u, None):
                            reasons.append("different_u")
                        if expected is None or native.program != expected:
                            reasons.append("different_full_program")
                        if anchor and not check(anchor, cell)["matched"]:
                            reasons.append("different_or_missing_entry")
                        if not reasons and not _logical_runtime(native):
                            reasons.append("native_q_u_identity_unverified")
                    if reasons:
                        rejected.append({"receipt": cell["receipt"], "reasons": reasons})
                    else:
                        support.append(cell)
                if support:
                    candidates[q] = {**support[0], "eligible_receipts": list(dict.fromkeys(
                        item["receipt"] for item in support
                    )), "other_eligible_runs": [item["run_id"] for item in support[1:]
                                               if item["run_id"] != support[0]["run_id"]]}
                else:
                    candidates[q] = {
                        "verified": False, **assignment, "expected_program": f"{q} → {u} fixed dispatch",
                        "expected_u": u, "expected_q": q, "reason": "missing_exact_program_at_registered_entry",
                        "checked": rejected,
                    }
    return stages, historical


def _primary(history, check):
    rows = list(history.values())
    summaries = {arm: count([cells.get(arm) for cells in rows]) for arm in ("A", "B", "C")}
    pairs = {}
    for arm in ("B", "C"):
        details = []
        for slot, arms in history.items():
            a, b = arms["A"], arms[arm]
            if all(cell.get("verified") and cell["matches_historical_program"] for cell in (a, b)):
                evidence = check(a, b)
                details.append({"slot": slot, "A": a["receipt"], arm: b["receipt"], **evidence,
                                "success_difference": int(a["success"]) - int(b["success"]),
                                "A_steps_minus_control": a["steps"] - b["steps"]})
        matched = [row for row in details if row["matched"]]
        pairs[arm] = {
            "expected": len(rows), "observed": len(matched), "missing": len(rows) - len(matched),
            "net_success_difference": sum(row["success_difference"] for row in matched),
            "net_complete_success_rate": sum(row["success_difference"] for row in matched) / len(rows)
            if len(rows) == len(matched) and rows else None,
            "per_block_required_net_successes": 1, "pairs": details,
        }
    return {"arms": summaries, "A_vs": pairs}


def analyze(block, spec):
    """Recompute one donor's source ranking, evaluation support and v6 primary metric."""
    root = Path(spec["root"])
    comparison_root = root.parent.parent
    registered = read(comparison_root / "registration.json")
    compiler, minimum, nominal = _frozen_policy(Path(spec["version"]))
    request = {"goal": "open_press", "invalid_sensor": False,
               "max_steps": registered["max_steps"], "timeout_s": registered["timeout_s"]}
    q_order, old, new = spec["q_order"], spec["old_u"], spec["new_u"]
    qs, us = compiler["INITIAL_QS"].copy(), compiler["INITIAL_US"].copy()
    actors = {}
    for name, path in spec["actors"].items():
        kind = name[-1]
        pool = qs if kind == "q" else us
        try:
            pool[name], actors[name] = _actor(Path(path), block, kind)
        except (*EVIDENCE_ERRORS, SyntaxError) as error:
            pool[name], actors[name] = None, {"directory": path, "reason": str(error)}
    sources = {
        (q, u): compiler["compile_pair"](qs[q], us[u], q_name=q, u_name=u).encode()
        if qs[q] is not None and us[u] is not None else None
        for q in q_order for u in (old, new)
    }
    cache = {}

    def check(a, b):
        left, right = cache[a["receipt"]], cache[b["receipt"]]
        checks = matching_fields(left, right)
        return {"matched": all(checks.values()), "entry_checks": checks, **compare_actions(left, right)}

    panels = _source_panel(spec, root, request, sources, actors, cache, minimum, nominal)
    ranked = {u: ranking(panel, q_order, u) for u, panel in panels.items()}
    choices = rule_paths(ranked[old]["choice"], ranked[new]["choice"])
    stages, historical = _historical(spec, root, request, sources, cache, minimum, nominal, check)
    primary = _primary(historical["confirmation"], check)
    return {
        "old_u": old, "new_u": new, "actors": actors, "rankings": ranked,
        "registration": str(comparison_root / "registration.json"), "frozen_sources": spec["version"],
        "runtime": str(comparison_root / "runtime.json"), "freeze": spec["freeze"],
        "historical_minimum_press_m": minimum, "nominal_soft_button_limit_m": nominal,
        "sources": {u: summarize(panel, choices if u == new else {}, check) for u, panel in panels.items()},
        **{stage: summarize(panel, choices, check) for stage, panel in stages.items()},
        "historical_candidates_checked": historical,
        "repeated_selection_indices": _aliases(root, comparison_root),
        "historical_v6_primary_metric": primary,
    }
