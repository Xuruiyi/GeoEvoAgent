import pytest

from geoevo.retainer_h3_analysis import CONDITIONS, pair_results


def panel(retained=20, returning=20):
    return [
        {
            "seed": seed,
            "condition": condition,
            "matched_entry": True,
            "new_u_pair_matched": True,
            "clean": {"feedback_carry": True, "feedback_reselect": True},
            "old_u_pair_verified": True,
            "old_u_target_rescue": condition == "returning" and seed in (1, 2),
            "old_u_reverse": False,
            "new_u_saved_steps": saved,
        }
        for seed in range(1, 9)
        for condition, saved in zip(CONDITIONS, (retained, returning), strict=True)
    ]


def test_reselection_at_boundary():
    result = pair_results(panel(), 20)
    assert result["disposition"] == "reselection_valuable_on_retainer"
    assert result["mean_saved_steps"] == 20
    assert result["old_u_returning_rescue_seeds"] == [1, 2]


@pytest.mark.parametrize(
    ("retained", "returning"),
    [(19, 20), (-1, 80)],
)
def test_cost_gate_rejects_low_mean_or_reverse_condition(retained, returning):
    assert not pair_results(panel(retained, returning), 20)["new_u_cost_passed"]


def test_new_cost_pass_alone_and_failed_slot_rejection():
    rows = panel()
    rows[-1]["old_u_reverse"] = True
    assert pair_results(rows, 20)["disposition"] == "cost_only_for_fixed_feedback"
    rows[-1]["clean"]["feedback_carry"] = False
    assert pair_results(rows, 20)["disposition"] == "confirmation_gate_not_met"


def test_unresolved_pair_does_not_reduce_registered_denominator():
    rows = panel()
    rows[-1]["new_u_pair_matched"] = False
    rows[-1]["new_u_saved_steps"] = None
    result = pair_results(rows, 20)
    assert result["disposition"] == "confirmation_gate_not_met"
    assert result["conditions"]["returning"]["registered_pairs"] == 8
    assert result["conditions"]["returning"]["observed_deltas"] == 7


def test_separate_matched_pairs_cannot_establish_a_cross_control_effect():
    rows = panel()
    rows[1]["matched_entry"] = False
    result = pair_results(rows, 20)
    assert result["old_u_panel_complete"] and result["new_u_cost_passed"]
    assert result["disposition"] == "cost_only_for_fixed_feedback"
