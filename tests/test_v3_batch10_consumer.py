"""Offline checks for public source selection and its real control entry."""

from __future__ import annotations

from copy import deepcopy
import json
import subprocess
import sys

import pytest

from geoevo import experiments, retainer_directional
from geoevo.m3_supplement import read
from geoevo.retainer_directional_fixture import FixtureAdapter
from geoevo.retainer_directional_policy import LEFT, source_for
from geoevo.retainer_directional_study import _assignment
from geoevo.v3_batch10_consumer import (
    ACTIONS,
    ARMS,
    compile_selector,
    first_commitment,
    freeze_effects,
    load_effects,
    rank_source_pairs,
    replace_context,
    replacement_cells,
    source_choice,
)

SCOPE = "independent-block-1:public-retainer"
CONTEXTS = ("retained", "returning")
MARGINS = {"opening_m": .003, "clearance_m": .003}
GOAL = {"opening_m": {"min": .076}, "clearance_m": {"min": .075}}
HIGH, LOW = .095, .070
PARTITION = "retainer-batch10-fit"
ENTRY = (
    "def select_retainer_opening(report, goal):\n"
    f"    return choose_source_action('returning', {GOAL!r}, {SCOPE!r})\n"
)


def source_pair(layout, kept, clear, *, context="retained", failed=False):
    pair = {"matched": True, "effects": []}
    for index, action in enumerate(ACTIONS):
        run_id = f"{layout}-{context}-{action}"
        pair["effects"].append({
            "action": action, "context": context, "status": "observed",
            "source_compliant": not (failed and action == "B"), "cost_steps": 80 + index * 10,
            "public": {"opening_m": kept[index], "clearance_m": clear[index]},
            "host_only": {"truth": .999},
            "provenance": {"run_id": run_id, "layout_id": layout, "slot": run_id,
                           "partition": PARTITION, "scoring_version": "host-fixture"},
            "actual_command": {"step_index": 20, "ok": True, "action": [index]},
            "action_decision": {"decision_step": 18, "actual_action_index": 20,
                                "read_status": "timely", "action_status": "executed"},
            "window": {"begin_step": 30, "end_step": 35},
        })
    return pair


def freeze(pairs, **kwargs):
    return freeze_effects(SCOPE, pairs, contexts=CONTEXTS, margins=MARGINS, **kwargs)


@pytest.fixture
def source_data():
    values = ((HIGH, HIGH, HIGH, HIGH), (HIGH, HIGH, HIGH, HIGH), (HIGH, HIGH, LOW, HIGH),
              (HIGH, LOW, LOW, LOW), (LOW, LOW, HIGH, LOW), (LOW, LOW, HIGH, LOW))
    return [source_pair(i, (a, b), (c, d), failed=i == 6)
            for i, (a, b, c, d) in enumerate(values, 1)]


def test_same_public_rows_choose_marginal_joint_and_complete_program(source_data, tmp_path):
    asset = freeze(source_data, source_partitions={PARTITION})
    assert asset == freeze(list(reversed(source_data)))
    assert "host_only" not in json.dumps(asset)
    assert source_choice(asset, "C", "retained", GOAL, SCOPE)["action"] == "C"
    assert source_choice(asset, "EFFECTS", "retained", GOAL, SCOPE)["action"] == "A"
    assert source_choice(asset, "LIBRARY", "retained", GOAL, SCOPE)["action"] == "A"
    choice = source_choice(asset, "JOINT", "retained", GOAL, SCOPE)
    assert choice["action"] == "B"
    assert choice["ranking"][0]["source_requests"] == 6
    assert choice["ranking"][0]["sources"] == [f"{i}-retained-B" for i in range(1, 4)]

    frozen = tmp_path / "effects.json"
    frozen.write_text(json.dumps(asset), encoding="utf-8")
    command = (
        "from pathlib import Path; import json, sys; "
        "from geoevo.v3_batch10_consumer import load_effects, source_choice; "
        f"print(json.dumps(source_choice(load_effects(Path(sys.argv[1])), 'JOINT', 'retained', {GOAL!r}, {SCOPE!r})))"
    )
    reply = subprocess.run([sys.executable, "-c", command, str(frozen)], check=True, capture_output=True, text=True)
    assert load_effects(frozen) == asset
    assert json.loads(reply.stdout) == choice


def test_freeze_keeps_missing_action_and_read_denominator(source_data):
    missing = deepcopy(source_data[:2])
    missing[0]["effects"][1]["actual_command"]["ok"] = False
    missing[1]["effects"][0]["window"]["begin_step"] = 10
    asset = freeze(missing)
    assert asset["table"]["retained"]["A"]["records"][1]["status"] == "missing_or_late_read"
    assert asset["table"]["retained"]["B"]["records"][0]["status"] == "action_unverified"
    assert asset["table"]["retained"]["A"]["requests"] == 2
    assert source_choice(asset, "JOINT", "retained", GOAL, SCOPE)["reason"] == "no_supported_action"
    assert source_choice(asset, "JOINT", "returning", GOAL, "wrong-scope")["reason"] == "missing_or_out_of_scope"
    assert source_choice(asset, "JOINT", "retained", GOAL, SCOPE, False)["action"] == "C"
    assert source_choice(asset, "JOINT", "retained", {"unknown": {"min": 1}}, SCOPE)["action"] == "C"
    with pytest.raises(ValueError, match="permitted source partitions"):
        freeze(missing, source_partitions={"target"})
    with pytest.raises(ValueError, match="duplicated"):
        freeze([missing[0], missing[0]])


def _execute_fixture(path, asset, arm):
    path.mkdir()
    request = experiments.ExperimentRequest.from_dict(_assignment(0, "returning", LEFT, "C", "directional-fixture"))
    (path / "program.py").write_text(source_for("C", selector_source=compile_selector(asset, arm, entry_source=ENTRY)))
    retainer_directional.execute(request, path, adapter_factory=FixtureAdapter)
    pair_path, = path.glob("*/run-*/pair.json")
    pair = read(pair_path)
    diag = pair["public_policy_diagnostics"]
    attempts = diag["opening_attempts"]
    trace = [json.loads(line) for line in (pair_path.parent / "episode/steps.jsonl").read_text().splitlines()]
    decision = {
        **attempts[0], "action": attempts[0]["candidate"], "read_status": "timely",
        "context": diag["frozen_selection"]["context"],
        "origin": "geometry" if diag["frozen_selection"]["action"] == "C" else "source",
    }
    return pair, diag, first_commitment(trace, decision)


def test_frozen_program_changes_native_command_and_keeps_normal_recovery(tmp_path):
    evidence = [source_pair(i, (LOW, HIGH), (LOW, HIGH), context="returning") for i in (1, 2)]
    asset = freeze(evidence)
    joint, choices, actual = _execute_fixture(tmp_path / "joint", asset, "JOINT")
    ordinary, baseline, geometric = _execute_fixture(tmp_path / "ordinary", asset, "C")
    assert choices["frozen_selection"]["action"] == "B"
    assert [row["candidate"] for row in choices["opening_attempts"]] == ["B"]
    assert [row["candidate"] for row in baseline["opening_attempts"]] == ["A", "B"]
    assert joint["host_evaluation"]["score"]["success"]
    assert ordinary["host_evaluation"]["score"]["success"]
    assert replacement_cells(["second", "first"], {"first": actual}, {"first": geometric}, maximum=1) == ("first",)

    alternative = freeze(evidence, support=[])
    replacement = replace_context(asset, alternative, "returning")
    changed, _, replayed = _execute_fixture(tmp_path / "replacement", replacement, "JOINT")
    assert replacement["table"]["retained"] == asset["table"]["retained"]
    assert changed["host_evaluation"]["score"]["success"]
    assert replayed == geometric
    stale_hypothesis = {"action": "B", "actual_action_index": None}
    assert first_commitment([], stale_hypothesis) is None
    assert replacement_cells(["first"], {"first": actual},
                             {"first": {**geometric, "prefix": [[]]}}, maximum=1) == ()


def test_equal_budget_uses_same_round_inputs_and_distinct_rankings():
    initial = [source_pair(1, (HIGH, HIGH), (HIGH, HIGH)),
               source_pair(1, (HIGH, HIGH), (HIGH, HIGH), context="returning")]
    learned = [source_pair(2, (LOW, HIGH), (LOW, HIGH)),
               source_pair(3, (HIGH, HIGH), (HIGH, HIGH), context="returning")]
    offers = {"retained": [4, 6], "returning": [5, 7]}
    arguments = {"contexts": CONTEXTS, "margins": MARGINS, "proxies": [GOAL],
                 "initial": initial, "learning": learned, "offers": offers}
    ranks = {arm: rank_source_pairs(arm, **arguments) for arm in ARMS}
    assert all({row["context"] for row in rank} == set(CONTEXTS) for rank in ranks.values())
    assert all(all(row["actions"] == ["A", "B"] and row["visits"] == (1, 1) for row in rank)
               for rank in ranks.values())
    assert ranks["DEC"][0]["context"] == "returning"
    assert ranks["BAL"][0]["context"] == "retained"
    assert ranks["SRC"][0]["context"] == "retained"
    assert offers == {"retained": [4, 6], "returning": [5, 7]}
