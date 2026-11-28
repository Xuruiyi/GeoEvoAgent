"""Recompute the frozen H3 archive comparison using read-only native evidence."""

from __future__ import annotations

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo import h3_archive_v6
from geoevo.experiments import ExperimentRequest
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
from geoevo.h3_retainer_receipts import _result
from geoevo.m3_report import read
from geoevo.m3_supplement_report import _stage_evidence
from geoevo.retainer_h3_analysis import matching_entry, selected_case
from geoevo.stop_screen import _clean_goal

BATCH = Path("outputs/h3-archive-comparison")


def _retainer_source(spec, root):
    code = spec_from_file_location("_archived_retainer_selection", root / "source-selection.py")
    archived = module_from_spec(code)
    # The archived analysis module sets sys.dont_write_bytecode when loaded.
    # Read its original text without creating a pyc in the historical directory.
    path = root / "source-selection.py"
    exec(compile(path.read_bytes(), str(path), "exec"), vars(archived))
    source = Path(spec["source_root"])
    registration = read(source / "registration.json")
    stage = registration["stages"][registration["active_stage"]]
    programs = {path["id"]: path["args"] for path in stage["paths"]}
    items, summary_matches = _stage_evidence(source, registration)
    policy, report = archived.frozen_module("retainer_policy"), archived.frozen_module("retainer_report")
    observed = {}
    for item in items:
        row = item["receipt"]
        if row["slot"] not in spec["source_slots"]:
            continue
        q, path_u = programs[row["u"]]
        u = "feedback" if path_u == "strong" else path_u
        base = {"q": q, "u": u, "receipt": str(source / row["slot"] / "receipt.json")}
        try:
            result = archived.cell(item, programs, policy, report)
            if not result["verified"]:
                raise ValueError(result.get("evidence_error", "unverified native source"))
            native = load_native(source / row["slot"])
            record = {**observation(native), **base, "success": result["qualified_full_success"],
                      "retainer_physical_constraints": result["physical_constraints"],
                      "constraint": bool(result["physical_constraints"]),
                      "policy_shell": result["policy_shell"], "frozen_program": str(source / result["frozen_program"])}
        except EVIDENCE_ERRORS as error:
            result = None
            record = {**base, "verified": False, "reason": str(error)}
            native = None
        observed[row["condition"], q, u] = (record, result, native)
    for slot in spec["source_slots"]:
        _, condition, q, u, _ = slot.split("-")
        q = {"short": "short_release", "long": "long_release"}.get(q, q)
        observed.setdefault((condition, q, u), ({
            "verified": False, "receipt": str(source / slot / "receipt.json"),
            "q": q, "u": u, "reason": "missing_registered_source",
        }, None, None))
    proof = {}
    source_results = {(c, q, u): result for (c, q, u), (_, result, _) in observed.items() if result}
    for condition in spec["conditions"]:
        try:
            # The original equivalence routine accepts the archive's condition list.
            archived.CONDITIONS = (condition,)
            proof[condition] = archived.empty_feedback_equivalence(policy, source_results)
        except EVIDENCE_ERRORS as error:
            proof[condition] = {"verified": False, "reason": str(error)}
    panels, cache = {}, {}
    for u in (spec["old_u"], spec["new_u"]):
        panel = panels[u] = {}
        for condition in spec["conditions"]:
            cells = panel[condition] = {}
            for q in spec["q_order"]:
                cell, _, native = observed[condition, q, u]
                if native:
                    cache[cell["receipt"]] = native
                    peers = [observed[condition, other, u][2] for other in spec["q_order"] if other != q]
                    cell["unmatched_source_peers"] = [
                        str(peer.receipt) for peer in peers if peer and not all(matching_fields(native, peer).values())
                    ]
                    cell["entry_compatible"] = not cell["unmatched_source_peers"]
                    if q == "empty" and u == spec["new_u"]:
                        cell["entry_compatible"] &= proof[condition]["verified"]
                cells[q] = cell

    def check(a, b):
        first, second = cache[a["receipt"]], cache[b["receipt"]]
        checks = matching_fields(first, second)
        return {"matched": all(checks.values()) and a["entry_compatible"] and b["entry_compatible"],
                "entry_checks": checks, **compare_actions(first, second)}

    return panels, check, proof, summary_matches


def _retainer(spec, budget):
    root = Path(spec["root"])
    source, check_source, proof, summary_matches = _retainer_source(spec, root)
    ranked = {u: ranking(panel, spec["q_order"], u) for u, panel in source.items()}
    old, new = spec["old_u"], spec["new_u"]
    rules = rule_paths(ranked[old]["choice"], ranked[new]["choice"])
    registration = read(root / "confirmation/registration.json")
    schedule = {slot["slot"]: ExperimentRequest(**slot) for slot in read(root / "confirmation/schedule.json")}
    cache, panel = {}, {u: {} for u in (old, new)}
    for slot in spec["confirmation_slots"]:
        seed, condition, q, u, repeat = slot.split("-")
        cells = panel[u].setdefault(f"{seed}/{condition}", {})
        folder = root / "confirmation" / slot
        base = {"verified": False, "receipt": str(folder / "receipt.json"), "q": q, "u": u}
        try:
            request = schedule[slot]
            if (request.seed, request.condition, request.repeat, request.q, request.u) != (
                int(seed), condition, int(repeat), q, f"{q}-{u}",
            ):
                raise ValueError(f"Historical slot differs from the manifest: {slot}")
            relative = str(folder.relative_to(root))
            attempt = _result(root, folder, request, budget["cases"])
            indexed = {"attempts": [attempt], "status": attempt["status"],
                       "selected_attempt": relative if attempt["verified"] else None}
            if not attempt["verified"]:
                raise ValueError(attempt["binding_issue"] or "Unverified confirmation attempt")
            details = selected_case(root.resolve(), request, indexed, f"{u}:{q}", u,
                                    registration["native_passive_settings"])
            if not details["verified"]:
                raise ValueError(f"Unverified carrier scoring or runtime: {slot}")
            native = load_native(folder)
            cell = observation(native)
            cell.update(success=details["clean"], failure_class=details["failure_class"],
                        timing=details["timing"], matched_basis="native retainer entry",
                        frozen_program=str(root / "confirmation/frozen-source" / f"{request.u}.py"))
            cache[cell["receipt"]] = (details, native)
            cells[q] = cell
        except EVIDENCE_ERRORS as error:
            cells[q] = {**base, "reason": str(error)}
    for u, groups in panel.items():
        for slot, cells in groups.items():
            for q in spec["q_order"]:
                cells.setdefault(q, {"verified": False, "q": q, "u": u, "slot": slot,
                                     "reason": "Q was outside the frozen 64-slot confirmation"})

    def check(a, b):
        (first, left), (second, right) = cache[a["receipt"]], cache[b["receipt"]]
        matches = matching_fields(left, right)
        compatible = all(matches.values()) and matching_entry(root, first, second)
        return {"matched": compatible, "entry_checks": matches, **compare_actions(left, right)}

    # Equal panels for the two controls. The adaptive rule uses the old Q on old U.
    combined = {}
    for rule, q in rules.items():
        old_q = rules["keep_old_q"] if rule == "reselect_q" else q
        combined[rule] = count([cells.get(choice) for u, choice in ((old, old_q), (new, q))
                                for cells in panel[u].values()])
    old_rules = {**rules, "reselect_q": rules["keep_old_q"]}
    return {
        "old_u": old, "new_u": new, "rankings": ranked, "empty_entry_proof": proof,
        "source_summary_matches": summary_matches,
        "sources": {u: summarize(cells, rules if u == new else {}, check_source) for u, cells in source.items()},
        "independent_selection": {"registered_slots": spec["independent_selection_slots"],
                                  "reason": "Historic 35006–35007 use other path sets and remain background."},
        "confirmation": summarize(panel[new], rules, check),
        "old_u_confirmation": summarize(panel[old], old_rules, check),
        "equal_old_new_u": {"rules": combined, "expected_per_u_per_rule": 16,
                           "reselect_vs_keep_total_saved_steps": (
                               combined["keep_old_q"]["cost"]["steps"] - combined["reselect_q"]["cost"]["steps"]
                               if all(combined[rule]["successes"] == 32 for rule in ("keep_old_q", "reselect_q"))
                               else None
                           )},
    }


def _stop(spec):
    root = Path(spec["root"])
    schedule = {row["slot"]: row for row in read(root / "schedule.json")}
    registration = read(root / "registration.json")
    hz = registration["config"]["control_hz"]
    panel, runs = {}, {}
    for group, slots in spec["groups"].items():
        cells = panel[group] = {}
        for role, slot in slots.items():
            folder = root / slot
            source = Path(spec["version"]) / f"{spec['paths'][role]}.py"
            try:
                native = load_native(folder)
                if read(folder / "request.json") != schedule[slot] or native.program != source.read_bytes():
                    raise ValueError("Native execution differs from historical stop registration")
                cell = observation(native)
                diagnosis = native.pair["public_policy_diagnostics"]
                normalized = []
                for event in diagnosis["control_events"]:
                    phase = event["phase"]
                    stage = phase.removeprefix("u_probe_").removeprefix("q_") if (
                        phase.startswith(("q_", "u_probe_"))
                    ) else phase
                    start, end = [round(event[key] * hz) for key in ("start_s", "end_s")]
                    if end - start != event["steps"] or not 0 <= start < end <= len(native.steps):
                        raise ValueError(f"Stop motion interval differs from native step range: {phase}")
                    normalized.append({"phase": phase, "aligned_phase": stage,
                                       "first_step": start + 1, "last_step": end,
                                       "steps": event["steps"], "target_xy_m": event["target_xy_m"]})
                cell.update(
                    success=_clean_goal(native.row, native.pair),
                    frozen_program=str(source), phase_intervals=normalized,
                    explicit_probe_steps=sum(e["steps"] for e in normalized if e["phase"].startswith("q_")),
                    inline_probe_steps=sum(e["steps"] for e in normalized if e["phase"].startswith("u_probe_")),
                    endpoint=native.pair["host_evaluation"]["final"],
                    first_commit_direction=diagnosis["first_commit_direction"],
                    routed_direction=diagnosis.get("routed_direction"),
                )
                runs[cell["receipt"]] = native
                cells[role] = cell
            except EVIDENCE_ERRORS as error:
                cells[role] = {"verified": False, "receipt": str(folder / "receipt.json"), "reason": str(error)}

    def check(a, b):
        left, right = runs[a["receipt"]], runs[b["receipt"]]
        fields = matching_fields(left, right)
        phases = [
            [{key: value for key, value in phase.items() if key != "phase"}
             for phase in item["phase_intervals"]]
            for item in (a, b)
        ]
        return {"matched": all(fields.values()), "entry_checks": fields, **compare_actions(left, right),
                "same_aligned_phase_intervals_and_targets": phases[0] == phases[1],
                "same_constraints_and_success": (a["constraints"], a["success"]) == (b["constraints"], b["success"])}

    paths = {"reselect_q": "routed", "keep_old_q": "paired", "always_empty": "strong"}
    # Old/new source choices are undefined on this equivalence control.
    result = summarize(panel, {}, check)
    result.update(
        path_scores={role: count([cells[role] for cells in panel.values()]) for role in paths.values()},
        same_u_comparison=["strong", "paired"], changed_u_comparisons=[
            list(pair) for pair in combinations(paths.values(), 2) if "routed" in pair
        ],
        source_or_selection="No source-Q reranking on this confirmation equivalence control.",
    )
    return result


def report(manifest):
    """Read only registered scopes, with zero new requests or actor entries."""
    parent = read(Path(manifest["parent_budget"]))
    if parent["status"] != "closed" or parent["project_remaining"] != manifest["opening_balance"]:
        raise ValueError("Archive manifest is inconsistent with the parent budget")
    if set(manifest["new_caps"].values()) != {0}:
        raise ValueError("Expected an offline zero-cost comparison")
    return {
        "mode": manifest["mode"],
        "retainer": _retainer(manifest["retainer"], parent),
        "v6": {name: h3_archive_v6.analyze(name, spec) for name, spec in manifest["v6"].items()},
        "stop": _stop(manifest["stop"]),
        "settlement": {
            "parent": manifest["parent_budget"], "status": "closed",
            "new_usage": dict.fromkeys(manifest["new_caps"], 0),
            "project_remaining": dict(parent["project_remaining"]),
            "formal_v6_and_M4": parent["formal_v6_and_M4"], "engineering_subagents": 0,
        },
    }


def main():
    """Run a local replay of scoring and pathname binding, without simulation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=BATCH / "manifest.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = report(read(args.manifest))
    if args.output:
        atomic_json(args.output, data)
    else:
        import json

        print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
