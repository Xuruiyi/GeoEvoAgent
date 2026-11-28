"""Equal-budget sampling menus, update isolation and three-block D0 admission."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json

import pytest
from test_v3_batch10_consumer import source_pair
from test_v3_batch10_protocol import close

from geoevo import v3_batch10_sampling as sampling
from geoevo import v3_batch10_source as source


def pair(seed, context, stage, *, arm="shared"):
    kept = (.070, .095) if context == "retained" else (.095, .095)
    result = source_pair(seed, kept, (.080, .090), context=context)
    result.update(context=context, layout_id=str(seed), status="observed")
    for row in result["effects"]:
        where = row["provenance"]
        where.update(partition=stage, run_id=f"{arm}-{where['run_id']}")
    return result


def _stage_report(batch, name, report):
    close(batch / name, report.get("decision", "sampling_source_closed"), unresolved=0, inflight=0)
    (batch / name / "report.json").write_text(json.dumps(report))


@pytest.fixture
def parent(tmp_path):
    name = "source-development-1"
    prior = [pair(41, "retained", name), pair(42, "returning", name)]
    _stage_report(tmp_path, name, {"decision": "source_gate_passed", "public_source": prior})
    (tmp_path / name / "registration.json").write_text(json.dumps({"profile": source.PROFILE}))
    close(tmp_path / "replication-target", "target_full_gain")
    close(tmp_path / "replication-replacement", "replacement_full_gain_supported")
    return tmp_path, prior


def test_three_sampling_blocks_are_unexposed_discriminable_and_dedupe_common_phases(parent):
    batch, prior = parent
    audit = sampling.preflight(prior)
    assert audit["admissible_menu"]
    assert audit["block_ceiling"] == 86
    assert audit["batch_ceiling"] == 258
    used = set()
    for number, item in audit["blocks"].items():
        menu = item["layout_menu"]
        offered = {seed for group in menu["offers"].values() for seed in group}
        layouts = offered | set(menu["initialize"].values()) | set(menu["selection"].values()) | set(
            menu["confirmation"].values()) | set(menu["target"])
        assert len(layouts) == 18
        assert layouts.isdisjoint(used)
        used.update(layouts)
        assert len(menu["target"]) == 4
        assert all(len(seeds) == 4 for seeds in menu["offers"].values())
        assert item["prior_ranks"]["DEC"][0]["context"] != item["prior_ranks"]["BAL"][0]["context"]
        initialization = sampling.stage_plan(batch, f"sampling-{number}-initialize")
        assert len(initialization["requests"]) == 4
        assert {row["q"] for row in initialization["requests"]} == {"closed_entry"}
    assert not sampling.preflight([])["admissible_menu"]
    with pytest.raises(ValueError, match="unexposed layout"):
        sampling.preflight(prior, excluded={next(iter(used))})


def test_four_rounds_share_candidate_menu_and_use_independent_role_tallies(parent):
    batch, _ = parent
    block = 1
    menu = sampling.panels(block)
    initialize = "sampling-1-initialize"
    initial = [pair(seed, context, initialize) for context, seed in menu["initialize"].items()]
    _stage_report(batch, initialize, {"public_source": initial})
    used = {arm: set() for arm in sampling.ARMS}
    for turn in range(1, 5):
        name = f"sampling-1-learning-{turn}"
        plan = sampling.stage_plan(batch, name)
        assert Counter(row["q"] for row in plan["requests"]) == dict.fromkeys(sampling.ARMS, 2)
        by_arm = {}
        for arm in sampling.ARMS:
            rows = [row for row in plan["requests"] if row["q"] == arm]
            selected = plan["ranks"][arm][0]
            assert {(row["seed"], row["condition"], row["u"]) for row in rows} == {
                (selected["layout_id"], selected["context"], action) for action in source.ACTIONS}
            assert selected["layout_id"] not in used[arm]
            used[arm].add(selected["layout_id"])
            by_arm[arm] = [pair(selected["layout_id"], selected["context"], name, arm=arm)]
        _stage_report(batch, name, {"public_source_by_arm": by_arm})
    assert all(len(choices) == 4 for choices in used.values())
    selection = "sampling-1-selection"
    assert len(sampling.stage_plan(batch, selection)["requests"]) == 4
    selection_rows = [pair(seed, context, selection) for context, seed in menu["selection"].items()]
    validation = [
        {"differences": {"opening_m": {"calibrated": True, "direction": int(row["context"] == "retained")},
                         "clearance_m": {"calibrated": True, "direction": 0}}}
        for row in selection_rows
    ]
    _stage_report(batch, selection, {"public_source": selection_rows, "host_source": validation})
    confirmation = "sampling-1-confirmation"
    confirmed = sampling.stage_plan(batch, confirmation)
    assert len(confirmed["requests"]) == 4
    initial_ids = {row["provenance"]["run_id"] for pair_ in initial for row in pair_["effects"]}
    for arm, asset in confirmed["sampling_assets"].items():
        records = [row for actions in asset["table"].values() for cell in actions.values() for row in cell["records"]]
        assert len(records) == 12
        assert {row["run_id"] for row in records if row["run_id"].startswith("shared-")} == initial_ids
        assert all(row["run_id"].startswith((f"{arm}-", "shared-")) for row in records)
    _stage_report(batch, confirmation, {"decision": "sampling_confirmation_passed"})
    (batch / confirmation / "registration.json").write_text(json.dumps(confirmed))
    target = sampling.stage_plan(batch, "sampling-1-target")
    assert len(target["requests"]) == 40
    assert Counter(row["u"] for row in target["requests"]) == dict.fromkeys(sampling.ROLES, 8)


def _good_blocks():
    return [{"id": number, "confirmed": True, "denominator_per_role": 8, "dec_violations": 0,
             "attributed": number < 3, "counts": {**dict.fromkeys(sampling.ROLES, 8 - number), "DEC": 8}}
            for number in (1, 2, 3)]


def test_formal_d0_threshold_is_per_comparator_per_block_and_uses_real_attribution():
    blocks = _good_blocks()
    assert sampling.formal_decision(blocks) == "formal_d0_research_admitted"
    assert sampling.formal_decision(blocks[:2]) == "independent_sampling_evidence_missing"
    duplicate = [*blocks[:2], {**blocks[2], "id": blocks[0]["id"]}]
    assert sampling.formal_decision(duplicate) == "independent_sampling_evidence_missing"

    no_local_gain = deepcopy(blocks)
    no_local_gain[0]["counts"]["BAL"] = 8
    no_local_gain[2]["counts"]["BAL"] = 4
    assert sampling.formal_decision(no_local_gain) == "sampling_complete_gain_not_met"
    no_average_gain = deepcopy(blocks)
    no_average_gain[2]["counts"]["C"] = 6
    assert sampling.formal_decision(no_average_gain) == "sampling_complete_gain_not_met"
    assert sampling.formal_decision([{**blocks[0], "attributed": False}, *blocks[1:]]) == "sampling_complete_gain_not_met"
    for fault in ({"dec_violations": 1}, {"confirmed": False}, {"denominator_per_role": 7}):
        assert (sampling.formal_decision([{**blocks[0], **fault}, *blocks[1:]])
                == "sampling_qualification_or_risk_failed")
