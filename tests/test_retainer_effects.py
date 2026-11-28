"""Retainer effect provenance, sampling bounds and frozen native commands."""

from copy import deepcopy
import os
from pathlib import Path

import pytest

from geoevo.comparison_evidence import endpoint
from geoevo.m3_supplement import read
from geoevo.retainer_directional_score import score
from geoevo.retainer_effects import (
    FIXTURE_MARGINS,
    compile_frozen,
    freeze,
    matched_effect_pair,
    project_effect,
    rehearse,
)


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory):
    supplied = os.environ.get("GEOEVO_RETAINER_EFFECTS_ARCHIVE")
    archive = Path(supplied) if supplied else tmp_path_factory.mktemp("retainer-effects")
    return archive, rehearse(archive)


def test_reordered_source_pairs_produce_identical_frozen_program(rehearsal):
    _, report = rehearsal
    asset = read(Path(report["selectors"]["retained-evidence"]))
    reproduced = freeze(list(reversed(asset["learning"])), list(reversed(asset["selection_evidence"])),
                        margins=asset["margins_m"], evidence_class="synthetic")
    assert reproduced == asset
    assert compile_frozen(reproduced) == compile_frozen(asset)
    for pair in asset["learning"]:
        assert pair["matched"] and pair["first_different_command_step"] == 17
        assert pair["differences"]["opening_m"]["direction"] == 1
        for effect in pair["effects"]:
            assert effect["source_compliant"]
            assert effect["read_status"] == "timely"
            assert effect["native"]["opening_m"] >= .060
            assert effect["window"]["end_step"] - effect["window"]["begin_step"] == 5
            assert effect["ingress"] is None
            assert effect["readiness"]["public"] and effect["readiness"]["native"]
            assert Path(effect["provenance"]["receipt"]).is_file()
            assert Path(effect["provenance"]["trace"]).is_file()


def test_same_workorder_actual_action_replacement_and_full_c_fallback(rehearsal):
    _, report = rehearsal
    retained, returning, fallback, baseline = report["targets"]
    assert report["physical_launches"] == report["model_entries"] == 0
    assert all(row["success"] for row in report["targets"])
    assert retained["frozen_selection"]["action"] == "A"
    assert retained["opening_actions"] == ["A", "B"]
    assert returning["frozen_selection"]["action"] == "B"
    assert returning["opening_actions"] == ["B"]
    assert fallback["frozen_selection"]["action"] == "C"
    assert fallback["frozen_selection"]["reason"] == "no_supported_action"
    assert fallback["opening_actions"] == baseline["opening_actions"] == ["A", "B"]
    assert baseline["frozen_selection"] is None
    assert report["interventions"]["changed_source"]["matched_entry"]["matched"]
    assert report["interventions"]["changed_source"]["action_comparison"]["first_different_command_step"] == 17
    assert report["interventions"]["same_data_fixed_c"]["action_comparison"]["equivalence"] == "whole_request"
    for row in report["targets"]:
        effect = row["effect"]
        assert effect["ingress"]["read_status"] == "timely"
        assert effect["ingress"]["native"]["outer_slack_m"] > 0
        assert effect["ingress"]["actual_crossing_step"] == effect["readiness"]["actual_ingress_step"]
        assert effect["window"]["handoff"]["status"] == "completed"


def test_rank_audit_accounts_for_remaining_pair_budget_and_selection(rehearsal):
    _, report = rehearsal
    for arm in report["sampling"].values():
        assert arm["registered_slots"] == arm["slots_used"] == 8
        assert all(row["enabled"] for row in arm["frozen_support"])
        for step in arm["rounds"]:
            assert step["before"][0]["rounds_left"] == 5 - step["round"]
            assert step["after"][0]["rounds_left"] == 4 - step["round"]
            assert len(step["run_ids"]) == 2
    a = report["returning_sampling"]["rounds"][-1]["after"]
    assert not next(row for row in a if row["context"] == "high_y" and row["action"] == "A")["can_reach_support"]
    assert next(row for row in a if row["context"] == "high_y" and row["action"] == "B")["can_reach_support"]

    a, b = report["independent_budget"]["arms"].values()
    assert a["registered_slots"] == b["registered_slots"] == 8
    assert set(a["registered_layouts"]).isdisjoint(b["registered_layouts"])
    run_ids = [{run for step in arm["rounds"] for run in step["run_ids"]} for arm in (a, b)]
    assert len(run_ids[0]) == len(run_ids[1]) == 8 and run_ids[0].isdisjoint(run_ids[1])
    assert run_ids[0] | run_ids[1] <= report["source_receipts"].keys()


def test_projection_keeps_missing_late_mismatch_and_historical_unknown(rehearsal):
    _, report = rehearsal
    asset = read(Path(report["selectors"]["retained-evidence"]))
    pair = asset["learning"][0]
    endpoints = [endpoint(Path(effect["provenance"]["receipt"]), score=score, evidence_class="synthetic")
                 for effect in pair["effects"]]
    left = deepcopy(endpoints[0])
    reading = next(item for item in left["workorder_execution"]["observations"] if item["id"] == "opening_hold_A")
    reading["sampled_step"] -= 1
    late = project_effect(left)
    assert late["status"] == "late" and late["native"]["opening_m"] is not None
    assert late["public"]["opening_m"] is None
    reading["valid"] = False
    assert project_effect(left)["status"] == "missing_read"
    mismatched = matched_effect_pair(endpoints[0], {**endpoints[1], "seed": endpoints[1]["seed"] + 10})
    assert mismatched["status"] == "mismatched"
    history = project_effect({"evidence_class": "historical_native", "original": {"run_id": "historical"},
                              "execution": {"handoff": {"ready_step": 55, "valid_through_step": None}}})
    assert history["status"] == "historical_unknown"
    assert history["provenance"]["run_id"] == "historical"
    assert history["window"]["handoff"]["ready_step"] == 55
    assert history["window"]["handoff"]["valid_through_step"] is None
    assert history["public"]["clearance_m"] is history["ingress"] is None

    wrong_partition = deepcopy(pair)
    wrong_partition["effects"][0]["provenance"]["partition"] = "target-qualification"
    with pytest.raises(ValueError, match="source partition"):
        freeze([wrong_partition], asset["selection_evidence"], margins=FIXTURE_MARGINS, evidence_class="synthetic")
