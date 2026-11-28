"""Apply the registered alignment qualification and source-learning decisions."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from itertools import combinations, permutations
from math import comb
from pathlib import Path
from statistics import mean

from geoevo import alignment_schedule as schedule
from geoevo.alignment_learning import (
    EffectDesign,
    EffectModel,
    EffectRow,
    FrozenSelector,
    Requirement,
    ValidationRow,
)
from geoevo.alignment_study import _program, _registered, freeze_json, records
from geoevo.comparison_evidence import action_comparison, compare_registered, match_entry
from geoevo.m3_supplement import read


def stage_report(root: Path, identity: str, rows: list[dict]) -> dict:
    config, _, _, directory = _registered(root, identity)
    expected = len(read(directory / "schedule.json")) if (directory / "schedule.json").is_file() else (
        config["physical_allocation"][identity]
    )
    cost = {key: sum(row.get(key) or 0 for row in rows)
            for key in ("steps", "simulator_s", "wall_s", "tool_calls")}
    verified = [row for row in rows if row["verified"]]
    return {
        "expected": expected, "verified": len(verified), "successes": sum(row["success"] for row in verified),
        "physical_violations": sum(bool(row["physical_violations"]) for row in verified),
        "states": dict(Counter(row["state"] for row in rows) if rows else {"not_started": expected}),
        "cost": cost, "slots": rows,
    }


def _timely(row: dict) -> bool:
    if not row["verified"]:
        return False
    public = row["public_information"]
    return public["timely"] and public["entry_readout"]["context"] == row["assignment"]["condition"]


def _calibrated(row: dict, config: dict) -> bool:
    if not _timely(row):
        return False
    errors = row["public_information"]["measurement_error"]
    limits = config["readout"]
    return bool(errors and errors["position_m"] <= limits["position_margin_m"]
                and errors["yaw_rad"] <= limits["yaw_margin_rad"])


def _same_entry(a: dict, b: dict, *, shared_prefix: bool = False) -> bool:
    if not (a and b and a["verified"] and b["verified"]):
        return False
    # The diagnostic is a different evaluation partition of the same registered reset cell.
    if b["partition"] == "target_evidence_replacement" and a["partition"] == "target_d0":
        b = {**b, "partition": a["partition"]}
    if not match_entry(a, b, before_q=shared_prefix)["matched"]:
        return False
    if not shared_prefix:
        return True
    try:
        first = action_comparison(a, b)["first_different_command_step"]
    except ValueError:
        return False
    boundaries = [row["public_information"]["commitment_step"] for row in (a, b)]
    return first is not None and None not in boundaries and first > max(boundaries)


def _source_valid(row: dict, config: dict) -> bool:
    return (_calibrated(row, config) and row["success"] and row["effect"]["status"] == "observed"
            and row["effect"]["actual_action"] == row["assignment"]["u"])


def development(root: Path) -> dict:
    config = read(root / "registration.json")
    rows = records(root, "p0-development")
    eligible = [row for row in rows if _source_valid(row, config)]
    combinations_by_layout = {}
    for seed, _ in config["layouts"]["p0-development"]:
        cells = [row for row in eligible if row["assignment"]["seed"] == seed]
        combinations_by_layout[str(seed)] = [
            [a["assignment"]["u"], b["assignment"]["u"]] for a, b in combinations(cells, 2)
            if _same_entry(a, b, shared_prefix=True)
        ]
    common = set.intersection(*(set(map(tuple, pairs)) for pairs in combinations_by_layout.values()))
    return {
        "ready": len(rows) == 8 and all(row["verified"] for row in rows) and bool(common),
        "verified": sum(row["verified"] for row in rows), "source_compliant_and_calibrated": len(eligible),
        "matched_pairs_by_layout": combinations_by_layout, "candidate_pairs": sorted(common),
        "readout": config["readout"], "eligible_prior": [_effect(row) for row in rows],
    }


def _source_tradeoff(config: dict, rows: list[dict]) -> dict:
    cells = {(row["assignment"]["seed"], row["assignment"]["u"]): row for row in rows}
    thresholds = config["readout"]
    position_floor = max(thresholds["position_difference_m"], 2 * thresholds["position_margin_m"])
    yaw_floor = max(thresholds["yaw_difference_rad"], 2 * thresholds["yaw_margin_rad"])
    by_pair = {}
    for position, yaw in permutations(schedule.ACTIONS, 2):
        points = []
        for seed, _ in config["layouts"]["p0-qualification"]:
            left, right = (cells.get((seed, action)) for action in (position, yaw))
            if left and right and all(_source_valid(row, config) for row in (left, right)) and _same_entry(
                left, right, shared_prefix=True
            ):
                a, b = (row["native_effect"] for row in (left, right))
                position_delta = b["position_error_m"] - a["position_error_m"]
                yaw_delta = abs(a["yaw_error_rad"]) - abs(b["yaw_error_rad"])
                points.append({"seed": seed, "position_delta_m": position_delta, "yaw_delta_rad": yaw_delta,
                               "supported": position_delta > position_floor and yaw_delta > yaw_floor})
        by_pair[f"{position}/{yaw}"] = points
    return {
        "position_floor_m": position_floor, "yaw_floor_rad": yaw_floor,
        "pairs": by_pair, "passing_pairs": [name for name, rows in by_pair.items()
                                            if len(rows) == 2 and all(row["supported"] for row in rows)],
    }


def _target_tradeoff(config: dict, rows: list[dict], pairs: list[str]) -> dict:
    cells = {(row["assignment"]["seed"], row["assignment"]["goal"], row["assignment"]["u"]): row
             for row in rows}
    layouts = config["layouts"]["p0-target"]
    references = {
        f"{seed}:{goal}": [action for action in (*schedule.ACTIONS, schedule.CONTROL) if (
            (row := cells.get((seed, goal, action))) and row["verified"] and row["success"]
        )]
        for seed, _ in layouts for goal in schedule.TARGETS
    }
    cross = []
    gap = []
    for name in pairs:
        position, yaw = name.split("/")
        held = {}
        for goal, winner, loser in zip(schedule.TARGETS, (position, yaw), (yaw, position), strict=True):
            observations = []
            for seed, _ in layouts:
                a, b, c = (cells.get((seed, goal, action)) for action in (winner, loser, schedule.CONTROL))
                matched = a and b and _same_entry(a, b, shared_prefix=True)
                timed = matched and _calibrated(a, config) and _calibrated(b, config)
                actual = (matched and a["effect"]["actual_action"] == winner
                          and b["effect"]["actual_action"] == loser)
                local_b = b.get("native_handoff") if b else None
                local_gap = bool(local_b and local_b["connected"] and not local_b["within_tolerance"])
                crossing = bool(timed and actual and a["success"] and not b["success"] and local_gap)
                c_local = c.get("native_handoff") if c else None
                credible_c = bool(c and _same_entry(a, c) and _timely(c) and not c["success"]
                                  and c["actual_first_contact"]
                                  and ((c_local and c_local["connected"] and not c_local["within_tolerance"])
                                       or c["physical_violations"]))
                observations.append({"seed": seed, "matched": bool(matched), "timely": bool(timed),
                                     "crossing": crossing, "attributable_C_gap": credible_c})
            held[goal] = observations
        if all(o["crossing"] for cells_for_goal in held.values() for o in cells_for_goal):
            cross.append({"pair": name, "goals": held})
            gap.extend({"pair": name, "goal": goal} for goal, observations in held.items()
                       if all(row["attributable_C_gap"] for row in observations))
    control = [row for row in rows if row["assignment"]["u"] == schedule.CONTROL]
    return {"solvable_references": references, "crossing_pairs": cross, "C_gap": gap,
            "timely_entries": sum(_timely(row) for row in rows),
            "calibrated_handoffs": sum(_calibrated(row, config) for row in rows),
            "C_successes": sum(row["verified"] and row["success"] for row in control),
            "C_registered": len(control)}


def p0_decision(root: Path) -> dict:
    config = read(root / "registration.json")
    source = _source_tradeoff(config, records(root, "p0-qualification"))
    targets = records(root, "p0-target")
    target = _target_tradeoff(config, targets, source["passing_pairs"])
    gates = {
        "complete_normal_entry_references": all(target["solvable_references"].values()),
        "independent_crossing_tradeoff": bool(target["crossing_pairs"]),
        "timely_discriminable_public_information": bool(source["passing_pairs"] and target["crossing_pairs"]),
        "attributable_C_gap": bool(target["C_gap"]),
    }
    dev = read(root / "p0-development" / "freeze.json") if (root / "p0-development" / "freeze.json").is_file() else {}
    return {"qualified": bool(dev.get("ready") and all(gates.values())), "gates": gates, "source": source,
            "target": target, "all_layouts": config["all_layouts"], "evidence_class": config["evidence_class"],
            "development_freeze": str(root / "p0-development" / "freeze.json")}


def _effect(row: dict) -> dict:
    assignment = row["assignment"]
    effect = row.get("effect") or {}
    if (not row["verified"] or effect.get("context") != assignment["condition"]
            or effect.get("action") != assignment["u"] or row.get("state") == "unmatched"):
        layout_id = assignment["sampling"].get("layout_id", f"{assignment['condition']}:{assignment['seed']}")
        return asdict(EffectRow(row.get("run_id"), layout_id, assignment["condition"],
                                assignment["u"], "unknown", pair_id=assignment["sampling"]["pair_id"]))
    return {**{key: value for key, value in effect.items() if key != "actual_action"},
            "connected": effect["connected"] is True}


def _validated(rows: list[dict]) -> list[ValidationRow]:
    result = []
    for row in rows:
        native = row.get("native_effect") or {}
        result.append(ValidationRow(
            EffectRow(**_effect(row)), native.get("position_error_m"), native.get("yaw_error_rad"),
            native.get("stable"), native.get("clear"), native.get("connected"),
            tuple(event["name"] for event in row.get("physical_violations", ())),
        ))
    return result


def _requirement(order: dict) -> Requirement:
    return Requirement(order["position_tolerance_m"], order["yaw_tolerance_rad"], order["requires_transfer"])


def _effect_design(config: dict) -> EffectDesign:
    return EffectDesign(
        schedule.CONTEXTS, schedule.ACTIONS,
        {name: _requirement(row) for name, row in config["proxies"].items()},
        config["readout"]["position_margin_m"], config["readout"]["yaw_margin_rad"], (100, 200, 400),
    )


def _source_rows(root: Path, block: str, stages) -> list[dict]:
    result = []
    for stage in stages:
        rows = records(root, f"{block}-{stage}")
        layouts = {}
        for row in rows:
            layouts.setdefault(row["assignment"]["seed"], []).append(row)
        for cells in layouts.values():
            verified = [row for row in cells if row["verified"]]
            # Even identical action streams are valid evidence for initialization or validation.
            matched = all(_same_entry(a, b) for a, b in combinations(verified, 2))
            if "-round-" in stage and len(verified) == 2:
                matched = matched and _same_entry(*verified, shared_prefix=True)
            result.extend(cells if matched else [{**row, "state": "unmatched"} for row in cells])
    return result


def _model(root: Path, config: dict, block: str, arm: str, previous: int) -> EffectModel:
    prior = read(root / "p0-development-prior.json")
    learning = _source_rows(root, block, ["initialize", *(f"{arm}-round-{i}" for i in range(1, previous + 1))])
    return EffectModel(_effect_design(config), prior=[EffectRow(**row) for row in prior],
                       learning=[EffectRow(**_effect(row)) for row in learning])


def _selector_path(root: Path, block: str, arm: str) -> Path:
    return root / "frozen" / block / arm / "selector.json"


def _require_done(root: Path, identity: str) -> None:
    path = root / identity / "report.json"
    pending = ("not_started", "awaiting_native_receipt", "reserved_without_proof")
    states = read(path)["states"] if path.is_file() else {"not_started": 1}
    if any(states.get(state, 0) for state in pending):
        raise ValueError(f"Run and reconcile the registered prerequisite {identity} first")


def stage_ready(root: Path, config: dict, block: str | None, stage: str) -> None:
    """Authorize only phases with the necessary original evidence."""
    if config["phase"] == "p0":
        if stage != "p0-development":
            lock = root / "p0-development" / "freeze.json"
            if not lock.is_file() or not read(lock)["ready"]:
                raise ValueError("Freeze the calibrated P0 source development before opening independent layouts")
        if stage == "p0-target" and "p0-qualification" in config["physical_allocation"]:
            _require_done(root, "p0-qualification")
        return
    if stage == "initialize":
        return
    _require_done(root, f"{block}-initialize")
    if "-round-" in stage:
        arm, number = stage.split("-round-")
        if int(number) > 1:
            _require_done(root, f"{block}-{arm}-round-{int(number) - 1}")
        return
    for arm in schedule.ARMS:
        for number in range(1, 5):
            _require_done(root, f"{block}-{arm}-round-{number}")
    if stage == "selection":
        return
    if any(not _selector_path(root, block, arm).is_file() for arm in schedule.ARMS):
        raise ValueError("Freeze selectors from independent source selection before confirmation")
    if stage == "confirmation":
        return
    _require_done(root, f"{block}-confirmation")
    if read(root / f"{block}-confirmation" / "report.json")["physical_violations"]:
        raise ValueError("Confirmation observed a physical violation. Preserve the remaining registered D0 slots.")
    if stage == "replacement":
        _require_done(root, f"{block}-target")


def _public_commitment(root: Path, block: str, assignment: dict) -> str | None:
    directory = root / f"{block}-target"
    receipt_path = directory / assignment["slot"] / "receipt.json"
    if not receipt_path.is_file():
        return None
    receipt = read(receipt_path)
    run_id = receipt.get("run_id")
    if not run_id:
        return None
    # The selector of diagnostic cells reads only procedure outputs and the native identity.
    run = receipt_path.parent / f"{assignment['seed']:04d}" / run_id
    path = run / "source/program-result.json"
    if not path.is_file():
        return None
    raw = read(path).get("result") or {}
    diagnostics = raw.get("policy_diagnostics") or {}
    first = next((value for value in diagnostics.get("commands", ())
                  if value["role"] in ("alignment", "align_grasp", "correction", "push")), None)
    return None if first is None else first["action"]


def p1_selected(root: Path, config: dict, block: str, stage: str) -> dict | None:
    if "-round-" in stage:
        arm, number = stage.split("-round-")
        ranking = _model(root, config, block, arm, int(number) - 1).rank_pairs(arm)
        return {**asdict(ranking[0]), "ranking": list(map(asdict, ranking))}
    if stage != "replacement":
        return None
    slots = read(root / f"{block}-target" / "schedule.json")
    decisions = {(slot["seed"], slot["goal"], slot["sampling"]["arm"]): _public_commitment(root, block, slot)
                 for slot in slots if slot["sampling"]["arm"] in ("DEC", "ENT")}
    cells = []
    contexts = set()
    for seed, context in config["layouts"][block]["target"]:
        for goal in schedule.TARGETS:
            first, second = (decisions[(seed, goal, arm)] for arm in ("DEC", "ENT"))
            if first and second and first != second:
                cells.append((seed, goal))
                contexts.add(context)
            if len(cells) == 2:
                break
        if len(cells) == 2:
            break
    for context in sorted(contexts):
        dec, ent = (read(_selector_path(root, block, arm)) for arm in ("DEC", "ENT"))
        dec["table"]["rows"][context] = ent["table"]["rows"][context]
        dec["selection"] = [row for row in dec["selection"] if row["context"] != context] + [
            row for row in ent["selection"] if row["context"] == context
        ]
        _freeze_selector(root, block, f"DEC-ENT-{context}", FrozenSelector.from_dict(dec))
    return {"cells": cells, "rule": "first two cells with different DEC and ENT commitment", "effects_from": "ENT"}


def _freeze_selector(root: Path, block: str, arm: str, selector: FrozenSelector) -> dict:
    from geoevo.alignment_policy import source_for

    path = _selector_path(root, block, arm)
    value = selector.to_dict()
    _program(source_for("frozen", selector_source=selector.selector_source()), path.with_name("program.py"))
    freeze_json(path, value)
    return {"selector": str(path), "supported": sum(row["enabled"] for row in value["selection"])}


def freeze(root: Path, stage: str | None, *, stop_evidence: Path | None = None) -> dict:
    config = read(root / "registration.json")
    if config["phase"] == "p0":
        if stage == "p0-development":
            _require_done(root, stage)
            result = development(root)
            freeze_json(root / stage / "freeze.json", result)
            return result
        if stage != "p0-decision":
            raise ValueError("Freeze p0-development or p0-decision")
        lock = read(root / "p0-development" / "freeze.json")
        if lock["ready"] and stop_evidence is None:
            for prerequisite in ("p0-qualification", "p0-target"):
                _require_done(root, prerequisite)
        result = p0_decision(root)
        if stop_evidence is not None:
            disposition = read(stop_evidence)
            if not disposition.get("reason") or not disposition.get("evidence"):
                raise ValueError("An early P0 stop requires a recorded reason and evidence")
            result.update(qualified=False, disposition=disposition)
        freeze_json(root / "p0-decision.json", result)
        freeze_json(root / "settlement-decision.json", result)
        return result
    if stage == "p1-decision":
        result = _p1_decision(root, config)
        freeze_json(root / "settlement-decision.json", result)
        return result
    if stage not in config["layouts"]:
        raise ValueError("Freeze a registered source block or p1-decision")
    _require_done(root, f"{stage}-selection")
    selected = _validated(_source_rows(root, stage, ["selection"]))
    return {arm: _freeze_selector(root, stage, arm, _model(root, config, stage, arm, 4).freeze(selected))
            for arm in schedule.ARMS}


def _replacement_evidence(target: list[dict], replaced: list[dict], additional: set[str]) -> list[dict]:
    cells = {(row["assignment"]["seed"], row["assignment"]["goal"], row["assignment"]["sampling"]["arm"]): row
             for row in target}
    result = []
    for other in replaced:
        seed, goal = (other["assignment"][key] for key in ("seed", "goal"))
        dec, ent = (cells[(seed, goal, arm)] for arm in ("DEC", "ENT"))
        matched = bool(_same_entry(dec, other, shared_prefix=True) and _same_entry(ent, other))

        def actual(row):
            return (row.get("actual_first_contact") or {}).get("action")

        shifted = bool(matched and actual(other) and actual(dec) and actual(other) == actual(ent) != actual(dec))
        winner = ((dec.get("public_information") or {}).get("decision") or {}).get("selector") or {}
        winning_row = winner["ranking"][0] if winner.get("ranking") else {}
        sources = sorted(additional.intersection(winning_row.get("support_runs", [])))
        result.append({"seed": seed, "goal": goal, "paired": matched, "first_contact_shifted": shifted,
                       "source_runs": sources, "replicates_direction": bool(
                           shifted and sources and dec["success"] and not ent["success"] and not other["success"]
                       )})
    return result


def _rank_convergence(root: Path, block: str) -> dict:
    orders = {}
    for arm in schedule.ARMS:
        choices = []
        for number in range(1, 5):
            path = root / f"{block}-{arm}-round-{number}" / "selection.json"
            if path.is_file():
                choices.append([(row["context"], row["actions"]) for row in read(path)["ranking"]])
        orders[arm] = choices
    return {arm: len(orders[arm]) == len(orders["DEC"]) == 4 and orders[arm] == orders["DEC"]
            for arm in schedule.ARMS if arm != "DEC"}


def _sign_results(bounds: list[list[int]]) -> dict:
    # Discard ties only when all block signs are known.
    directions = [1 if lo > 0 else -1 if hi < 0 else 0 if lo == hi == 0 else None for lo, hi in bounds]
    known = [sign for sign in directions if sign]
    tail = min(known.count(1), known.count(-1))
    p = min(1.0, 2 * sum(comb(len(known), k) for k in range(tail + 1)) / 2 ** len(known))
    return {"directions": directions, "two_sided_p": p if None not in directions else None}


def _p1_decision(root: Path, config: dict) -> dict:
    blocks = {}
    for block, panel in config["layouts"].items():
        target = records(root, f"{block}-target")
        roles = {arm: {} for arm in (*schedule.ARMS, schedule.CONTROL)}
        expected = [(seed, goal) for seed, _ in panel["target"] for goal in schedule.TARGETS]
        for row in target:
            assignment = row["assignment"]
            roles[assignment["sampling"]["arm"]][(assignment["seed"], assignment["goal"])] = row
        contrasts = compare_registered(expected, roles, pairs=[
            ("DEC", arm) for arm in ("BAL", "ENT", "SRC", schedule.CONTROL)
        ])
        for contrast in contrasts["comparisons"].values():
            paired = [row for row in contrast["pairs"] if row["state"] in ("paired", "shared_run")]
            delta = sum(int(row["candidate"]["success"]) - int(row["control"]["success"]) for row in paired)
            contrast.update(net=delta, net_bounds=[delta - contrast["missing"], delta + contrast["missing"]])
        confirm = _validated(_source_rows(root, block, ["confirmation"]))
        confirmations = {
            arm: FrozenSelector.from_dict(read(path)).confirm(confirm)
            for arm in schedule.ARMS if (path := _selector_path(root, block, arm)).is_file() and confirm
        }
        dec_path = _selector_path(root, block, "DEC")
        additional = {row["run_id"] for row in read(dec_path)["learning"]
                      if row["pair_id"].startswith("DEC-round-") and row["status"] == "observed"} if (
            dec_path.is_file()
        ) else set()
        replacement = _replacement_evidence(target, records(root, f"{block}-replacement"), additional)
        blocks[block] = {"comparisons": contrasts, "confirmation": confirmations, "replacement": replacement,
                         "same_rank_all_four_rounds_as_DEC": _rank_convergence(root, block),
                         "DEC_violations": sum(bool(row.get("physical_violations")) for row in roles["DEC"].values())}
    averages = {
        name: mean(block["comparisons"]["comparisons"][name]["net_bounds"][0] for block in blocks.values())
        for name in ("DEC_vs_BAL", "DEC_vs_ENT", "DEC_vs_SRC", "DEC_vs_C")
    }
    gates = {
        "per_block_paired_net_at_least_1": all(
            row["net_bounds"][0] >= 1 for value in blocks.values() for row in value["comparisons"]["comparisons"].values()
        ),
        "equal_block_mean_at_least_2": all(value >= 2 for value in averages.values()),
        "DEC_zero_physical_violations": all(value["DEC_violations"] == 0 for value in blocks.values()),
        "evidence_replacement_in_two_blocks": sum(
            any(row["replicates_direction"] for row in value["replacement"]) for value in blocks.values()
        ) >= 2,
        "independent_source_confirmation": all(
            len(value["confirmation"]) == len(schedule.ARMS)
            and all(row["eligible"] for row in value["confirmation"].values()) for value in blocks.values()
        ),
    }
    uncertainty = {
        name: _sign_results([block["comparisons"]["comparisons"][name]["net_bounds"] for block in blocks.values()])
        for name in averages
    }
    return {"qualified": all(gates.values()), "gates": gates, "mean_net_lower": averages,
            "block_signs": uncertainty, "blocks": blocks}


def report(root: Path, identity: str | None = None) -> dict:
    config = read(root / "registration.json")
    if identity:
        return stage_report(root, identity, records(root, identity))
    panels = {}
    for _, _, name in schedule.physical_stages(config):
        panels[name] = {key: value for key, value in stage_report(root, name, records(root, name)).items()
                        if key != "slots"}
    decision_name = "p0-decision.json" if config["phase"] == "p0" else "settlement-decision.json"
    path = root / decision_name
    return {"id": config["id"], "stages": panels, "decision": read(path) if path.is_file() else None,
            "budget": read(root / "budget.json")}
