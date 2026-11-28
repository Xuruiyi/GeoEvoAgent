"""Batch 10 opening-only Panda entry and host-validated paired source projection."""

from __future__ import annotations

from collections import defaultdict

from geoevo import retainer_directional as task
from geoevo import retainer_directional_policy as policy
from geoevo.comparison_evidence import action_comparison, match_entry
from geoevo.retainer_effects import matched_effect_pair
from geoevo.retainer_source import _host_validation, _public_effect
from geoevo.task_intake import workorder_request

MARGINS_M = {"opening_m": .004, "clearance_m": .005}
RESOLUTION_M = {"opening_m": .003, "clearance_m": .008}
PROFILE = "retainer-v15-paired-opening"
REVISED_PROFILE = "retainer-v15-paired-opening-v2"
ARBITRATED_PROFILE = "retainer-v15-paired-opening-v3"
ACTIONS = tuple(policy.CANDIDATES)
SOURCE_PERMISSION = "registered public work order, calibrated readouts and executed controls for frozen D0/D1 context"


def public_order(condition):
    """Attach the operator's assembly label to the otherwise common inspection order."""
    if condition not in task.CONDITIONS:
        raise ValueError("Use a registered public assembly condition")
    order = task.public_workorder(policy.INSPECTION)
    order["instruction"] += f" Public assembly setting: {condition}."
    return order


def schedule(partition, cells):
    """Register both candidates against each unchanged cell."""
    return [workorder_request(
        task.WORKER_MODULE, public_order(condition), slot=f"{seed}-{condition}-{action}", seed=seed,
        condition=condition, partition=partition, q="closed_entry", u=action,
        sampling={"retainer_side_view": True},
    ).to_dict() for seed, condition in cells for action in ACTIONS]


def source_for(action, *, profile=PROFILE):
    """Use the normal v15 source check and real candidate strokes."""
    if action not in ACTIONS or profile not in (PROFILE, REVISED_PROFILE, ARBITRATED_PROFILE):
        raise ValueError("Use a frozen source action and control profile")
    source = policy.source_for(action, control_profile=policy.SAME_VIEW_PREGRASP)
    return apply_profile(source, profile)


def apply_profile(source, profile):
    """Apply only the qualified candidate delta to the common executable."""
    if profile == PROFILE:
        return source
    if profile not in (REVISED_PROFILE, ARBITRATED_PROFILE):
        raise ValueError("Unknown batch 10 control profile")
    original = '''    if payload is None or not overhead_current:
        payload, payload_pixels = side_target(obs, 1)
        cube_origin = report.get("side_cube_origin")
    else:
        cube_origin = report["cube_origin"]'''
    revised = '''    payload, payload_pixels = side_target(obs, 1)
    cube_origin = report.get("side_cube_origin")'''
    if source.count(original) != 1:
        raise ValueError("The v15 mixed-view opening branch has changed")
    source = source.replace(original, revised)
    source = source.replace(
        'return min(displacement, payload[0] - cube_origin[0]), payload, "retainer_sideview"',
        'return (displacement + payload[0] - cube_origin[0]) / 2, payload, "retainer_sideview"',
    )
    return arbitrate_unload(source) if profile == ARBITRATED_PROFILE else source


def arbitrate_unload(program):
    """Accept a calibrated side pair when the same-frame top pair is rejected."""
    original = (
        '    if len(valid) == 2:\n'
        '        conflict |= abs(frames[valid[0]]["opening_m"] - frames[valid[1]]["opening_m"]) > .012'
    )
    if program.count(original) != 1:
        raise ValueError("The v15 paired unload arbitration has changed")
    return program.replace(
        original,
        '    if valid == ["retainer_sideview"] and frames["agentview"]["invalid_reason"] == "geometry_disagreement":\n'
        '        conflict = False\n' + original,
    )


def paired_source(rows):
    """Use the registered denominator and keep native validation outside the export."""
    groups = defaultdict(dict)
    for row in rows:
        request = row["assignment"]
        if request["workorder"] != public_order(request["condition"]):
            raise ValueError("Source input differs from the common public inspection")
        group = groups[request["seed"], request["condition"]]
        if request["u"] in group:
            raise ValueError("Duplicate assignment in matched source pair")
        group[request["u"]] = row

    public_pairs, host = [], []
    for (seed, condition), group in groups.items():
        if group.keys() != set(ACTIONS):
            raise ValueError("A matched source cell always contains both registered slots")
        records = [group[action] for action in ACTIONS]
        result = matched_effect_pair(*records, margins=MARGINS_M, resolution=RESOLUTION_M)
        public = {key: result[key] for key in ("matched", "status", "first_different_command_step")}
        public.update(layout_id=str(seed), context=condition, effects=[])
        if all(row["verified"] for row in records) and match_entry(*records, before_q=True)["matched"]:
            commands = action_comparison(*records)
        else:
            commands = None
        validation = []
        for effect, row in zip(result["effects"], records, strict=True):
            projection = _public_effect(effect, row)
            projection["context"] = condition
            public["effects"].append(projection)
            validation.append(_host_validation(effect, row))
        public_pairs.append(public)
        host.append({"seed": seed, "condition": condition, "status": result["status"],
                     "differences": result["differences"], "commands": commands, "rows": validation})
    return public_pairs, host


def development_gate(pairs, host):
    """Check legal source completion, calibrated separation and executed timing."""
    if len(pairs) != 4:
        return False
    for pair, truth in zip(pairs, host, strict=True):
        if (not pair["matched"] or pair["status"] != "observed"
                or not pair["first_different_command_step"]
                or not all(item["source_compliant"] for item in pair["effects"])
                or not all(delta["calibrated"] for delta in truth["differences"].values())):
            return False
        differences = truth["differences"]
        if pair["context"] == "retained" and differences["opening_m"]["direction"] != 1:
            return False
    return True
