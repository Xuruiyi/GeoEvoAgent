"""Equal-budget sampling plan, role-isolated source updates, and D0 admission."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from statistics import mean

from geoevo import v3_batch10_source as source
from geoevo import v3_batch10_target as target
from geoevo.alignment_learning import ARMS
from geoevo.comparison_evidence import match_entry
from geoevo.m3_supplement import read
from geoevo.v3_batch10_consumer import freeze_effects, rank_source_pairs

CONTEXTS = target.CONDITIONS
PHASE_SLOTS = {"initialize": 4, "learning": 32, "selection": 4, "confirmation": 4,
               "target": 40, "replacement": 2}
ROLES = (*ARMS, "C")
# Public engineering proxies precede the independent deployment panel.
PROXIES = ({"opening_m": {"min": .060}, "clearance_m": {"min": .070}},
           {"opening_m": {"min": .084}, "clearance_m": {"min": .075}})
MODULES = (__name__, target.__name__, "geoevo.v3_batch10_consumer", "geoevo.alignment_learning")


def panels(block):
    """Allocate all phase layouts and four equal opportunities on either public condition."""
    if block not in (1, 2, 3):
        raise ValueError("Register exactly three independent sampling blocks")
    anchor = 79000 + block * 100
    return {
        "initialize": dict(zip(CONTEXTS, (anchor + 1, anchor + 2), strict=True)),
        "offers": {context: tuple(anchor + 10 + index * 10 + turn for turn in range(4))
                   for index, context in enumerate(CONTEXTS)},
        "selection": dict(zip(CONTEXTS, (anchor + 31, anchor + 32), strict=True)),
        "confirmation": dict(zip(CONTEXTS, (anchor + 41, anchor + 42), strict=True)),
        "target": tuple(anchor + 51 + index for index in range(4)),
    }


def _stage(block, phase):
    return f"sampling-{block}-{phase}"


def _closed(batch, block, phase):
    archive = batch / _stage(block, phase)
    budget = read(archive / "budget.json")
    if budget["status"] != "closed" or budget["unresolved"] or budget["inflight"]:
        raise ValueError(f"Close and reconcile {archive.name} before advancing")
    return read(archive / "report.json")


def _effects(report, arm=None):
    return report["public_source"] if arm is None else report["public_source_by_arm"][arm]


def rank(arm, initial, history, offers):
    used = {(pair["context"], int(pair["layout_id"])) for pair in history}
    available = {context: [seed for seed in choices if (context, seed) not in used]
                 for context, choices in offers.items()}
    return rank_source_pairs(arm, contexts=CONTEXTS, margins=source.MARGINS_M, proxies=PROXIES,
                             initial=initial, learning=history, offers=available)


def preflight(prior, *, excluded=()):
    """Verify isolated layout budgets and distinguishable public information values."""
    used = set(excluded)
    plans = {}
    for block in (1, 2, 3):
        plan = panels(block)
        layouts = [*plan["initialize"].values(), *(seed for group in plan["offers"].values() for seed in group),
                   *plan["selection"].values(), *plan["confirmation"].values(), *plan["target"]]
        if len(layouts) != len(set(layouts)) or used.intersection(layouts):
            raise ValueError("Sampling phases require distinct unexposed layout allocations")
        used.update(layouts)
        orders = {arm: rank(arm, prior, (), plan["offers"]) for arm in ARMS}
        values = {round(row["score"], 12) for row in orders["DEC"]}
        plans[block] = {"layout_menu": plan, "prior_ranks": orders, "discriminable": len(values) >= 2}
    return {"blocks": plans, "block_ceiling": sum(PHASE_SLOTS.values()),
            "batch_ceiling": 3 * sum(PHASE_SLOTS.values()),
            "admissible_menu": all(item["discriminable"] for item in plans.values())}


def _source_plan(stage, cells, profile):
    return {"branch": "sampling", "role": "sampling-source", "worker": source.task.WORKER_MODULE,
            "adapter": __name__, "sampling_phase": stage.split("-", 2)[2],
            "requests": source.schedule(stage, cells),
            "programs": {action: source.source_for(action, profile=profile) for action in source.ACTIONS}}


def _history(batch, block, before):
    return [_closed(batch, block, f"learning-{turn}") for turn in range(1, before)]


def _frozen_assets(stage, initial, history, select):
    support = set()
    for pair, truth in zip(_effects(select), select["host_source"], strict=True):
        if (pair["matched"] and pair["status"] == "observed"
                and all(row["source_compliant"] for row in pair["effects"])
                and all(delta["calibrated"] for delta in truth["differences"].values())
                and any(delta["direction"] for delta in truth["differences"].values())):
            support.update((pair["context"], action) for action in source.ACTIONS)
    return {arm: freeze_effects(
        f"{stage}:{arm}", [*initial, *(pair for round_ in history for pair in _effects(round_, arm))],
        contexts=CONTEXTS, margins=source.MARGINS_M, support=support, minimum_support=2,
    ) for arm in ARMS}


def stage_plan(batch, stage):
    """Generate one phase from its closed same-role predecessors."""
    from geoevo.v3_batch10_protocol import _development, passed_branch

    if not passed_branch(batch, ("replication",)):
        raise ValueError("Sampling requires an independent replication of the same attributable pilot benefit")
    profile = _development(batch)
    _, number, phase = stage.split("-", 2)
    block = int(number)
    plan = panels(block)
    base = {"preregistration": str(batch / "sampling-protocol.md"), "profile": profile,
            "data_permission": source.SOURCE_PERMISSION, "modules": MODULES}
    if phase == "initialize":
        developer = next(batch / f"source-development-{face}" / "report.json" for face in (2, 1)
                         if (batch / f"source-development-{face}" / "budget.json").is_file())
        check = preflight(_effects(read(developer)))
        if not check["admissible_menu"]:
            raise ValueError("The shared public development prior cannot distinguish legal sampling offers")
        return {**base, **_source_plan(stage, ((seed, context) for context, seed in plan[phase].items()), profile),
                "sampling_admission": check["blocks"][block]}
    initial = _effects(_closed(batch, block, "initialize"))
    if phase.startswith("learning-"):
        turn = int(phase[-1])
        if turn not in range(1, 5):
            raise ValueError("Each role has four additional source pairs")
        reports = _history(batch, block, turn)
        ranks, requests = {}, []
        for arm in ARMS:
            previous = [pair for report in reports for pair in _effects(report, arm)]
            ranks[arm] = list(rank(arm, initial, previous, plan["offers"]))
            first = ranks[arm][0]
            assignments = source.schedule(stage, [(first["layout_id"], first["context"])])
            requests.extend({**row, "slot": f"{arm}-{row['slot']}", "q": arm} for row in assignments)
        return {**base, **_source_plan(stage, (), profile), "requests": requests, "ranks": ranks,
                "sampling_roles": list(ARMS), "sampling_reuse": block}
    reports = _history(batch, block, 5)
    if phase == "selection":
        return {**base, **_source_plan(stage, ((seed, context) for context, seed in plan[phase].items()), profile)}
    selection = _closed(batch, block, "selection")
    if phase == "confirmation":
        assets = _frozen_assets(stage, initial, reports, selection)
        return {**base, **_source_plan(stage, ((seed, context) for context, seed in plan[phase].items()), profile),
                "sampling_assets": assets}
    confirmation = _closed(batch, block, "confirmation")
    if confirmation["decision"] != "sampling_confirmation_passed":
        raise ValueError("No qualifying independent sampling confirmation")
    assets = read(batch / _stage(block, "confirmation") / "registration.json")["sampling_assets"]
    target_base = {**base, "branch": "sampling", "worker": target.WORKER_MODULE, "adapter": __name__}
    if phase == "target":
        return {**target_base, "role": "sampling-target", "sampling_assets": assets,
                "requests": target.schedule(stage, plan["target"], arms=ROLES),
                "programs": {arm: target.source_for(arm, profile=profile, asset=assets.get(arm)) for arm in ROLES},
                "replacement_limit": 2, "comparison_order": ["ENT", "BAL", "SRC", "C"]}
    if phase != "replacement":
        raise ValueError("Unknown sampling phase")
    primary_stage = _stage(block, "target")
    selected = read(batch / primary_stage / "replacement-actions.json")["selected"]
    if not selected:
        raise ValueError("No action-attributable target cell meets the frozen replacement rule")
    original = _closed(batch, block, "target")
    from geoevo.v3_batch10_protocol import ENTRY_FIELDS, target_outcome

    prior_rows = {row["assignment"]["slot"]: row for row in original["rows"]}
    programs, requests = {}, []
    for index, item in enumerate(selected, 1):
        arm = f"DEC-SWAP-{index}"
        other = item["arm"]
        primary, control = (prior_rows[item[key]] for key in ("primary_slot", "comparison_slot"))
        if not (primary["verified"] and control["verified"] and match_entry(primary, control, before_q=True)["matched"]):
            raise ValueError("Replacement requires the original matched native pair")
        alternate = deepcopy(assets["DEC"])
        if other in assets:
            alternate["table"][item["context"]] = deepcopy(assets[other]["table"][item["context"]])
        else:
            for row in alternate["table"][item["context"]].values():
                row["enabled"] = False
        programs[arm] = target.source_for("DEC", profile=profile, asset=alternate)
        request = target.request(item["goal"], item["context"], item["seed"], arm, stage)
        item.update(replacement_slot=request["slot"], primary_outcome=target_outcome(primary),
                    comparison_outcome=target_outcome(control),
                    original_entry={key: primary[key] for key in ENTRY_FIELDS})
        requests.append(request)
    return {**target_base, "role": "sampling-replacement", "paired_reuse": primary_stage,
            "selected_replacements": selected, "requests": requests, "programs": programs}


def score_receipt(run, pair, receipt):
    """Use independent host score and the separately traced first command."""
    from geoevo.v3_batch10_protocol import score_receipt as score_target

    return score_target(run, pair, receipt)


def score_source(config, rows):
    """Keep shared physical observations and independent append paths distinct."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["assignment"]["q"]].append(row)
    if "sampling_roles" in config:
        by_arm = {arm: source.paired_source(group) for arm, group in groups.items()}
        return {"public_source_by_arm": {arm: parts[0] for arm, parts in by_arm.items()},
                "host_source_by_arm": {arm: parts[1] for arm, parts in by_arm.items()}}
    pairs, host = source.paired_source(rows)
    return {"public_source": pairs, "host_source": host}


def source_decision(config, monitored):
    if config["sampling_phase"] != "confirmation":
        return "sampling_source_closed"
    pairs, host = monitored["public_source"], monitored["host_source"]
    by_context = {row["condition"]: row for row in host}
    retained = by_context.get("retained", {}).get("differences", {}).get("opening_m", {})
    if (len(pairs) != 2 or not all(pair["matched"] and pair["status"] == "observed" and
            all(row["source_compliant"] for row in pair["effects"]) for pair in pairs)
            or retained.get("direction") != 1):
        return "sampling_confirmation_failed"
    return ("sampling_confirmation_passed" if all(
        all(actions[action]["enabled"] for action in source.ACTIONS)
        for actions in (asset["table"]["retained"] for asset in config["sampling_assets"].values()))
        else "sampling_confirmation_failed")


def stage_decision(config, rows):
    if any(row["disposition"] == "not_started" for row in rows):
        return "pending"
    return ("sampling_target_closed" if config["role"] == "sampling-target" else "sampling_replacement_closed")


def stage_summary(config, rows):
    """Keep arm denominators, paired behavior, and replacement attribution visible."""
    from geoevo.v3_batch10_protocol import TERMINAL, target_outcome
    from geoevo.v3_batch10_protocol import stage_summary as replacement_summary

    if config["role"] == "sampling-replacement":
        result = replacement_summary({**config, "role": "replacement", "target_branch": "full_gain"}, rows)
        return {**result, "attributed": any(row["supports_branch"] for row in result["results"])}

    tallies = {}
    indexed = {(row["assignment"]["seed"], row["assignment"]["goal"], row["assignment"]["u"]): target_outcome(row)
               for row in rows}
    cells = list(dict.fromkeys((seed, goal) for seed, goal, _ in indexed))
    if len(cells) != 8 or len(indexed) != 40:
        raise ValueError("A sampling deployment registers eight original independent cells per arm")
    for arm in ROLES:
        results = [indexed[seed, goal, arm] for seed, goal in cells]
        success = [item for item in results if item["disposition"] == "compliant"]
        tallies[arm] = {"denominator": len(results), "compliant": len(success),
                        "violations": sum(item["disposition"] == "violation" for item in results),
                        "failed": sum(item["disposition"] == "failed" for item in results),
                        "missing": sum(item["disposition"] not in TERMINAL for item in results),
                        "steps": sum(item["steps"] or 0 for item in results),
                        "worker_seconds": sum(item["wall_s"] or 0 for item in results)}
    comparisons = {}
    for arm in ROLES[1:]:
        paired = [(indexed[seed, goal, "DEC"], indexed[seed, goal, arm]) for seed, goal in cells]
        compare = [(left["first_command"], right["first_command"]) for left, right in paired]
        costs = [right["steps"] - left["steps"] for left, right in paired
                 if left["disposition"] == right["disposition"] == "compliant"]
        comparisons[arm] = {
            "net_compliant": tallies["DEC"]["compliant"] - tallies[arm]["compliant"],
            "paired_step_savings": costs,
            "compared_commands": sum(bool(left and right) for left, right in compare),
            "command_differences": sum(bool(left and right and left["command"] != right["command"])
                                       for left, right in compare),
        }
    return {
        "arms": tallies, "comparisons": comparisons,
        "formal_input": {"counts": {arm: item["compliant"] for arm, item in tallies.items()},
                         "denominator_per_role": 8, "dec_violations": tallies["DEC"]["violations"],
                         "missing": sum(item["missing"] for item in tallies.values())},
    }


def formal_decision(blocks):
    """Apply the registered complete-first-delivery threshold to three independent blocks."""
    if len(blocks) != 3 or len({block["id"] for block in blocks}) != 3:
        return "independent_sampling_evidence_missing"
    controls = (*ARMS[1:], "C")
    if any(not block["confirmed"] or set(block["counts"]) != set(ROLES)
           or block["denominator_per_role"] != 8 or block["dec_violations"] or block.get("missing") for block in blocks):
        return "sampling_qualification_or_risk_failed"
    gains = {arm: [block["counts"]["DEC"] - block["counts"][arm] for block in blocks] for arm in controls}
    if (sum(block["attributed"] for block in blocks) >= 2
            and all(min(differences) >= 1 and mean(differences) >= 2 for differences in gains.values())):
        return "formal_d0_research_admitted"
    return "sampling_complete_gain_not_met"
