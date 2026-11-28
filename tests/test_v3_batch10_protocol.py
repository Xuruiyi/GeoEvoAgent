"""Preflight the frozen native phase bindings and original-denominator decisions."""

from __future__ import annotations

import ast
from copy import deepcopy
import json

import pytest
from test_v3_batch10_consumer import source_pair

from cap_harness.runtime import _ProgramValidator
from geoevo import v3_batch10_protocol as protocol
from geoevo import v3_batch10_sampling as sampling
from geoevo import v3_batch10_source as source
from geoevo import v3_batch10_target as target


def close(path, decision, **fields):
    path.mkdir(parents=True, exist_ok=True)
    (path / "budget.json").write_text(json.dumps({"status": "closed", "decision": decision, **fields}))


def source_panel(layouts, partition, *, retained_effect=1):
    pairs, truths = [], []
    for layout in layouts:
        for context in target.CONDITIONS:
            pair = source_pair(layout, (.077, .096), (.079, .080), context=context)
            pair.update(context=context, layout_id=str(layout), status="observed", first_different_command_step=20)
            for item in pair["effects"]:
                item["provenance"].update(partition=partition)
            truths.append({"condition": context, "seed": layout, "differences": {
                "opening_m": {"direction": retained_effect if context == "retained" else 0, "calibrated": True},
                "clearance_m": {"direction": 0, "calibrated": True},
            }})
            pairs.append(pair)
    return pairs, truths


def test_source_fit_freezes_supported_condition_and_confirmation_never_refits(tmp_path):
    stage = "pilot-fit-1"
    pairs, truth = source_panel((101, 102), stage)
    assert protocol.source_stage_decision({"partition": stage, "source_role": "fit"}, pairs, truth) == protocol.SOURCE_FIT
    close(tmp_path / stage, protocol.SOURCE_FIT)
    (tmp_path / stage / "report.json").write_text(json.dumps({"public_source": pairs, "host_source": truth}))
    asset, direction = protocol._fit_asset(tmp_path, "pilot-1")
    assert direction == {"retained": {"opening_m": 1}, "returning": {}}
    assert all(cell["enabled"] for cell in asset["table"]["retained"].values())
    assert not any(cell["enabled"] for cell in asset["table"]["returning"].values())

    confirmation = {"source_role": "confirm", "source_asset": deepcopy(asset), "fit_directions": direction}
    checked, measured = source_panel((103, 104), "pilot-confirm-1")
    assert protocol.source_stage_decision(confirmation, checked, measured) == protocol.SOURCE_CONFIRMED
    assert confirmation["source_asset"] == asset
    with pytest.raises(ValueError, match="reuse a layout or native run"):
        protocol.source_stage_decision(confirmation, pairs, truth)
    measured[0]["differences"]["opening_m"]["direction"] = -1
    assert protocol.source_stage_decision(confirmation, checked, measured) == "source_confirmation_failed"


def test_stage_gates_require_host_references_both_source_confirmations_and_same_pilot_benefit(tmp_path):
    development = tmp_path / "source-development-1"
    close(development, "source_gate_passed")
    (development / "registration.json").write_text(json.dumps({"profile": source.PROFILE}))
    ref = protocol.stage_plan(tmp_path, "target-reference", (301, 302))
    assert len(ref["requests"]) == 8
    assert ref["role"] == "reference"
    with pytest.raises(ValueError, match="Close target-reference"):
        protocol.stage_plan(tmp_path, "pilot-fit-1", (401, 402))
    close(tmp_path / "target-reference", "reference_passed")
    fitted = protocol.stage_plan(tmp_path, "pilot-fit-1", (401, 402))
    assert len(fitted["requests"]) == 8
    assert fitted["source_role"] == "fit"
    rows, truths = source_panel((401, 402), "pilot-fit-1")
    close(tmp_path / "pilot-fit-1", protocol.SOURCE_FIT)
    (tmp_path / "pilot-fit-1" / "report.json").write_text(json.dumps({"public_source": rows, "host_source": truths}))
    confirmation = protocol.stage_plan(tmp_path, "pilot-confirm-1", (411, 412))
    assert len(confirmation["requests"]) == 8
    assert confirmation["source_asset"]["scope"] == "pilot-1"
    close(tmp_path / "pilot-confirm-1", protocol.SOURCE_CONFIRMED)
    (tmp_path / "pilot-confirm-1" / "registration.json").write_text(json.dumps(confirmation))
    with pytest.raises(ValueError, match="Close pilot-confirm-2"):
        protocol.stage_plan(tmp_path, "pilot-target-1", (501, 502, 503))
    close(tmp_path / "pilot-confirm-2", protocol.SOURCE_CONFIRMED)
    panel = protocol.stage_plan(tmp_path, "pilot-target-1", (501, 502, 503))
    assert len(panel["requests"]) == 24
    assert panel["source_asset"]["scope"] == "pilot-1"
    for program in panel["programs"].values():
        _ProgramValidator().visit(ast.parse(program))
    with pytest.raises(ValueError, match="same attributable benefit"):
        protocol.stage_plan(tmp_path, "replication-fit", (601, 602))

    for block in (1, 2):
        close(tmp_path / f"pilot-target-{block}", "target_full_gain")
        close(tmp_path / f"pilot-replacement-{block}", "replacement_full_gain_supported")
    replication = protocol.stage_plan(tmp_path, "replication-fit", (601, 602))
    assert len(replication["requests"]) == 8
    assert protocol.passed_branch(tmp_path, ("pilot-1", "pilot-2")) == "full_gain"


def test_new_reference_gates_bind_the_latest_independent_qualification(tmp_path):
    development = tmp_path / "source-development-2"
    close(development, "source_gate_passed")
    (development / "registration.json").write_text(json.dumps({"profile": source.REVISED_PROFILE}))
    close(tmp_path / "target-reference", "reference_technical_stop")
    first = tmp_path / protocol.REFERENCE_SUPPLEMENT
    close(first, "reference_failed")
    (first / "registration.json").write_text("{}")
    plan = protocol.stage_plan(tmp_path, protocol.REFERENCE_ARBITRATION, (301, 302))
    assert len(plan["requests"]) == 8
    assert [slot["u"] for slot in plan["requests"][:2]] == ["A", "B"]

    newest = tmp_path / protocol.REFERENCE_ARBITRATION
    newest.mkdir()
    (newest / "registration.json").write_text("{}")
    with pytest.raises(ValueError, match="Close target-reference-arbitration"):
        protocol.stage_plan(tmp_path, "pilot-fit-1", (401, 402))
    close(newest, "reference_passed")
    fit = protocol.stage_plan(tmp_path, "pilot-fit-1", (401, 402))
    assert fit["reference_qualification"] == str(newest / "budget.json")


def target_rows(stage="pilot-target-1", *, control_steps=300, joint_steps=270):
    return [{"assignment": request, "disposition": "compliant", "wall_s": 2,
             "steps": joint_steps if request["u"] == "JOINT" else control_steps,
             "native_score": {"continuous_opening_m": .092, "continuous_inspection_clearance_m": .090,
                              "placement_error_m": .004, "placement_speed_m_per_s": .005}}
            for request in target.schedule(stage, (501, 502, 503))]


def test_target_full_and_cost_gates_include_every_slot_and_real_quality():
    config = {"role": "target"}
    rows = target_rows()
    assert protocol.stage_decision(config, rows) == "target_equal_quality_cost"
    assert protocol.stage_decision({**config, "required_branch": "full_gain"}, rows) == "target_benefit_not_replicated"
    joint = next(row for row in rows if row["assignment"]["u"] == "JOINT")
    joint["native_score"]["placement_error_m"] = .010
    assert protocol.stage_decision(config, rows) == "target_benefit_gate_failed"
    for row in rows[:3]:
        row["disposition"] = "failed"
    assert protocol.stage_decision(config, rows) == "target_full_gain"
    joint["disposition"] = "unresolved"
    assert protocol.stage_decision(config, rows) == "pending"
    result = protocol.stage_summary(config, rows)
    assert result["registered_cells"] == 6
    assert result["arms"]["C"]["net_gain_bounds"] == [0, 1]
    joint["disposition"] = "violation"
    assert protocol.stage_decision(config, rows) == "target_real_violation"


@pytest.mark.parametrize(("role", "primary_role", "arms", "comparison"), [
    ("target", "JOINT", target.ARMS, "LIBRARY"),
    ("sampling-target", "DEC", sampling.ROLES, "ENT"),
])
def test_replacement_cell_order_uses_only_action_records(tmp_path, monkeypatch, role, primary_role, arms, comparison):
    candidates = target.schedule("pilot-target-1", (501, 502, 503), arms=arms)
    config = {"role": role, "requests": candidates, "comparison_order": [comparison, "C"], "replacement_limit": 4}
    for case in candidates:
        receipt = tmp_path / case["partition"] / case["slot"] / "receipt.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_text("host terminal withheld")

    def commitment(_, request):
        primary = request["u"] == primary_role
        return {"action": "B" if primary else "A", "context": "retained", "step": 12,
                "origin": "source" if primary else "public_geometry", "command": [1 if primary else 0], "prefix": []}

    monkeypatch.setattr(protocol, "_action", commitment)
    frozen = protocol.freeze_target_actions(tmp_path, config)
    assert [(row["seed"], row["goal"]) for row in frozen["selected"]] == [
        (seed, goal) for seed in (501, 502) for goal in target.GOALS]
    assert {row["arm"] for row in frozen["selected"]} == {comparison}
    assert json.loads((tmp_path / "replacement-actions.json").read_text()) == frozen


def test_replacement_requires_the_same_entry_and_real_command_for_attribution(monkeypatch):
    quality = {"continuous_opening_m": .090, "continuous_inspection_clearance_m": .090,
               "placement_error_m": .004, "placement_speed_m_per_s": .005}
    command = {"action": "B", "context": "retained", "step": 11, "command": [1], "prefix": []}
    outcome = {"disposition": "compliant", "steps": 300, "quality": quality}
    config = {"role": "replacement", "target_branch": "equal_quality_cost", "selected_replacements": [{
        "replacement_slot": "same-cell", "primary_outcome": {**outcome, "steps": 270},
        "comparison_outcome": outcome, "comparison": command, "original_entry": {"partition": "target"},
    }]}
    row = {"assignment": {"slot": "same-cell"}, "partition": "swap", "verified": True,
           "disposition": "compliant", "steps": 290, "native_score": quality, "first_command": command}

    def paired_entry(left, right, *, before_q):
        return {"matched": before_q and left["partition"] == right["partition"]}

    monkeypatch.setattr(protocol, "match_entry", paired_entry)
    assert protocol.stage_decision(config, [row]) == "replacement_equal_quality_cost_supported"
    assert protocol.stage_decision(config, [{**row, "steps": 275}]) == "replacement_no_attribution"
    assert protocol.stage_decision(config, [{**row, "verified": False}]) == "replacement_no_attribution"
    assert (protocol.stage_decision(config, [{**row, "first_command": {**command, "step": 15}}])
            == "replacement_no_attribution")
