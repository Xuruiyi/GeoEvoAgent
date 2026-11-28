"""Offline experiments for the shared V3 learner and CaP selector."""

from dataclasses import asdict, replace
from itertools import product
import json
import math

import numpy as np
import pytest
from scipy.special import digamma, gammaln

from cap_harness.artifacts import redact
from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutor
from geoevo import alignment_learning as learning
from geoevo.alignment_learning import (
    EffectDesign,
    EffectModel,
    EffectRow,
    FrozenSelector,
    Requirement,
    ValidationRow,
)

DESIGN = EffectDesign(
    contexts=("negative", "positive"),
    actions=("center", "left", "right", "segmented"),
    proxy={
        "wide": Requirement(0.070, 0.45, False),
        "position": Requirement(0.022, 0.30),
        "yaw": Requirement(0.052, 0.10),
        "mixed": Requirement(0.030, 0.14),
    },
    position_margin_m=0.002,
    yaw_margin_rad=0.01,
    cost_edges_steps=(100, 180),
)


def effect(context, action, layout, *, pair_id=None, offset=0.0):
    favored = "left" if context == "negative" else "right"
    position, angle, cost = {
        "center": (0.012, 0.22, 112),
        favored: (0.034, 0.05, 154),
        ("left" if favored == "right" else "right"): (0.057, 0.31, 163),
        "segmented": (0.024, 0.12, 196),
    }[action]
    return EffectRow(
        run_id=f"{layout}-{action}",
        layout_id=layout,
        context=context,
        action=action,
        status="observed",
        position_error_m=position + offset,
        yaw_error_rad=(angle - offset) * (-1 if context == "negative" else 1),
        stable=True,
        clear=True,
        cost_steps=cost,
        source_compliant=True,
        connected=True,
        pair_id=pair_id,
    )


def panel(prefix):
    return tuple(
        effect(context, action, f"{prefix}-{context}")
        for context, action in product(DESIGN.contexts, DESIGN.actions)
    )


def validation(prefix):
    return tuple(
        ValidationRow(
            row,
            native_position_error_m=row.position_error_m + 0.001,
            native_yaw_error_rad=row.yaw_error_rad - 0.003,
            native_stable=True,
            native_clear=True,
            native_connected=True,
        )
        for row in panel(prefix)
    )


def test_dec_matches_full_joint_enumeration():
    prior = panel("p0-prior")
    initial = [row for row in panel("common-init") if row.context == "negative"]
    model = EffectModel(DESIGN, prior=prior, learning=initial)
    best = model.pick_pair("DEC")
    categories = model._categories
    reward = np.array(
        [
            [
                not isinstance(category, str)
                and learning.alignment_accepts(*category[:-1], asdict(goal), DESIGN.tolerances())
                for category in categories
            ]
            for goal in DESIGN.proxy.values()
        ]
    )
    left, right = best.actions
    predictions = {
        action: reward @ model.posterior(best.context, action) for action in DESIGN.actions
    }
    before = np.maximum.reduce(tuple(predictions.values()))
    other = np.maximum.reduce(
        tuple(predicted for action, predicted in predictions.items() if action not in (left, right))
    )
    left_counts = model._counts[best.context, left]
    right_counts = model._counts[best.context, right]
    left_new = (reward + predictions[left][:, None] * left_counts.sum()) / (left_counts.sum() + 1)
    right_new = (reward + predictions[right][:, None] * right_counts.sum()) / (
        right_counts.sum() + 1
    )
    after = np.maximum(
        other[:, None, None], np.maximum(left_new[:, :, None], right_new[:, None, :])
    )
    joint = np.outer(model.posterior(best.context, left), model.posterior(best.context, right))
    expected = ((after * joint).sum(axis=(1, 2)) - before).mean() / 4
    assert best.score == pytest.approx(expected)
    assert best.score > 0


def entropy(alpha):
    total = alpha.sum()
    return (
        np.sum(gammaln(alpha))
        - gammaln(total)
        + (total - len(alpha)) * digamma(total)
        - (alpha - 1) @ digamma(alpha)
    )


def test_ent_scores_parameter_entropy_gain():
    model = EffectModel(DESIGN, prior=panel("prior"), learning=panel("init"))
    context = "negative"
    actions = ("center", "left")
    assigned = model.pick_pair("ENT", {context: actions})
    expected = 0
    for action in actions:
        alpha = model._counts[context, action]
        after = []
        for index in range(len(alpha)):
            increased = alpha.copy()
            increased[index] += 1
            after.append(entropy(increased))
        expected += entropy(alpha) - model.posterior(context, action) @ after
    assert assigned.score == pytest.approx(expected / 2, abs=5e-9)


def test_four_rounds_share_frozen_selector_and_respect_independent_support():
    prior = panel("p0-prior")
    initial = [row for row in panel("common-init") if row.context == "negative"]
    moves_by_arm = {}
    frozen_by_arm = {}
    for arm in learning.ARMS:
        observed = list(initial)
        history = []
        for round_index in range(4):
            model = EffectModel(DESIGN, prior=prior, learning=observed)
            ranking = model.rank_pairs(arm)
            best = ranking[0]
            assert len(ranking) == 12
            assert len(set(best.actions)) == 2
            layout = f"{arm}-round-{round_index}-{best.context}"
            observed += [
                effect(best.context, action, layout, pair_id=layout, offset=0.0005 * round_index)
                for action in best.actions
            ]
            history.append((best.context, best.actions))
        moves_by_arm[arm] = history
        assert len(observed) == 12
        model = EffectModel(DESIGN, prior=prior, learning=observed)
        frozen = model.freeze(validation("selection"))
        frozen_by_arm[arm] = frozen
        compiled = frozen.to_dict()
        restored = FrozenSelector.from_dict(json.loads(json.dumps(compiled, sort_keys=True)))
        reversed_model = EffectModel(DESIGN, prior=reversed(prior), learning=reversed(observed))
        assert compiled == reversed_model.freeze(reversed(validation("selection"))).to_dict()
        assert restored.to_dict() == compiled
        assert restored.selector_source() == frozen.selector_source()
        assert restored.confirm(validation("confirmation"))["eligible"]
        assert restored.to_dict() == compiled
        assert any(row["enabled"] for row in frozen.selection)
        for row in frozen.selection:
            assert row["enabled"] == (len(set(row["learning_layouts"])) >= 2)
        for context, target in product(DESIGN.contexts, DESIGN.proxy.values()):
            expected = restored.choose(context, target)
            source = restored.selector_source() + (
                f"\nresult = choose_action({context!r}, {asdict(target)!r}, True)\n"
            )
            ca_p = ProgramExecutor(ToolRegistry()).execute_program(source)
            assert ca_p.ok, ca_p.error
            assert redact(ca_p.result) == expected
            if expected["action"] == "C":
                continue
            ranking = expected["ranking"]
            assert all(row["sources"] for row in ranking)
            assert all(row["action"] in frozen.table["rows"][context] for row in ranking)
            assert restored.choose(context, target, allowed_actions=[])["action"] == "C"
        assert restored.choose("other-mechanism", DESIGN.proxy["wide"])["action"] == "C"
        assert restored.choose("negative", DESIGN.proxy["wide"], valid=False)["action"] == "C"
        assert restored.choose("negative", Requirement(0.001, 0.005))["action"] == "C"
    assert len({tuple(history) for history in moves_by_arm.values()}) >= 2
    for frozen in frozen_by_arm.values():
        assert frozen.choose("negative", DESIGN.proxy["position"])["action"] == "center"
        assert frozen.choose("negative", DESIGN.proxy["yaw"])["action"] == "left"
        assert frozen.choose("negative", DESIGN.proxy["mixed"])["action"] == "C"


def test_missing_and_failed_receipts_keep_distinct_learning_categories():
    prefix = "losses"
    rows = []
    for status in learning.STATUSES:
        layout = f"{prefix}-{status}"
        row = replace(effect("negative", "center", layout), status=status)
        if status != "observed":
            row = replace(row, source_compliant=False)
        rows.append(row)
    model = EffectModel(DESIGN, learning=[*rows, rows[0]])
    assert len(model.learning) == len(learning.STATUSES)
    mass = learning.PRIOR_MASS / len(model._categories)
    counts = model._counts["negative", "center"]
    assert counts.sum() == pytest.approx(learning.PRIOR_MASS + len(learning.STATUSES) - 1)
    for category in learning.FAILURES:
        assert counts[model._category_index[category]] == pytest.approx(mass + 1)
    with pytest.raises(ValueError, match="recorded twice"):
        EffectModel(DESIGN, learning=[rows[0], replace(rows[0], run_id="other-native")])


def test_selection_masks_bad_rows_and_confirmation_blocks_promotion_without_refit():
    model = EffectModel(DESIGN, prior=panel("prior"), learning=[*panel("one"), *panel("two")])
    selection = list(validation("selection"))
    selection[0] = replace(selection[0], native_yaw_error_rad=1.1, native_connected=False)
    frozen = model.freeze(selection)
    assert frozen.table["rows"]["negative"].keys() == set(DESIGN.actions) - {"center"}
    assert "false_readiness" in frozen.selection[0]["errors"]
    assert frozen.choose("negative", DESIGN.proxy["mixed"])["action"] == "segmented"
    serialized = frozen.to_dict()
    serialized["table"]["rows"]["negative"].clear()
    assert frozen.table["rows"]["negative"]
    confirmation = list(validation("confirmation"))
    confirmation[1] = replace(confirmation[1], violations=("table_collision",))
    before = frozen.to_dict()
    outcome = frozen.confirm(confirmation)
    assert outcome["requests"] == 8
    assert outcome["observed"] == 8
    assert math.isfinite(outcome["mean_neg_log_likelihood"])
    assert not outcome["eligible"]
    assert frozen.to_dict() == before
    with pytest.raises(ValueError, match="independent"):
        frozen.confirm(validation("selection"))


def test_selection_never_counts_prior_or_independent_check_as_second_learning_layout():
    model = EffectModel(DESIGN, prior=panel("prior"), learning=panel("one"))
    frozen = model.freeze(validation("selection"))
    assert all(not row["enabled"] for row in frozen.selection)
    assert frozen.choose("negative", DESIGN.proxy["wide"])["action"] == "C"
    with pytest.raises(ValueError, match="independent"):
        model.freeze(validation("one"))
