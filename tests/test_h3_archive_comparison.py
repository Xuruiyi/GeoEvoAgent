"""Focused checks for evidence support, tie-breaking and early failures."""

from geoevo.h3_archive_evidence import compare, count, ranking, rule_paths, summarize


def observed(run, seed, steps=100, *, success=True, constraint=False):
    return {
        "verified": True, "run_id": run, "seed": seed, "goal": "open_press",
        "condition": f"s{seed}", "steps": steps, "success": success, "constraint": constraint,
    }


def matching_entry(a, b):
    return {"matched": a["condition"] == b["condition"]}


def test_missing_exact_independent_comparator_stays_in_denominator():
    panel = {
        "s0-r1": {"generated": observed("A-low", 0), "empty": {
            "verified": False, "expected_u": "A-u",
            "checked": [{"receipt": "shared/selection/s0-r1/receipt.json", "reasons": ["different_u"]}],
        }},
        "s1-r1": {"generated": observed("A-high", 1), "empty": {
            "verified": False, "expected_u": "A-u", "reason": "missing_exact_program",
        }},
    }
    result = summarize(panel, rule_paths("generated", "generated"), matching_entry)
    pairs = result["rule_pairs"]
    shared, missing = pairs["reselect_q_vs_keep_old_q"], pairs["reselect_q_vs_always_empty"]
    assert (shared["expected_pairs"], shared["observed_pairs"], shared["shared_path_pairs"]) == (2, 2, 2)
    assert shared["independent_distinct_path_pairs"] == 0
    assert result["unique_rule_runs"] == 2
    assert (missing["expected_pairs"], missing["observed_pairs"], missing["missing_pairs"]) == (2, 0, 2)
    assert missing["mean_clean_step_saving"] is None
    assert missing["pairs"][0]["control"]["checked"][0]["reasons"] == ["different_u"]
    assert result["rules"]["always_empty"]["successes"] == 0
    assert result["rules"]["always_empty"]["mean_steps_all"] is None


def test_fixed_source_needs_all_conditions_and_uses_registered_tie_order():
    panel = {
        "low": {"empty": observed("1", 0, 101), "nudge": observed("2", 0, 100),
                "B1-A-q": observed("3", 0, 100), "short_only": observed("4", 0, 1)},
        "high": {"empty": observed("5", 1, 100), "nudge": observed("6", 1, 100),
                 "B1-A-q": observed("7", 1, 100), "short_only": {"verified": False}},
    }
    result = ranking(panel, ["empty", "nudge", "B1-A-q", "short_only"], "A-u")
    assert result["choice"] == "nudge"
    assert result["ties_at_best"] == ["nudge", "B1-A-q"]
    assert result["unsupported"] == {"short_only": ["high"]}


def test_early_failure_is_counted_but_is_not_a_step_saving():
    failed = observed("early", 0, 17, success=False)
    panel = {"low": {"empty": failed, "nudge": observed("success", 0, 150),
                     "fast_violation": observed("violated", 0, 12, success=True, constraint=True)}}
    ranks = ranking(panel, ["empty", "nudge", "fast_violation"], "A-u")
    assert [row["route"]["q"] for row in ranks["ranked"]] == ["nudge", "empty", "fast_violation"]
    assert ranks["ranked"][1]["mean_steps"] == 17
    result = compare(panel, rule_paths("nudge", "empty"), matching_entry)["reselect_q_vs_keep_old_q"]
    assert result["observed_pairs"] == 1
    assert result["success_losses"] == 1
    assert result["mean_clean_step_saving"] is None
    assert count([failed])["failed_cost"]["steps"] == 17
    assert compare(panel, rule_paths("nudge", "fast_violation"), matching_entry)[
        "reselect_q_vs_keep_old_q"
    ]["clean_cost_pairs"] == 0


def test_one_native_execution_cannot_cover_two_registered_trials():
    first = observed("same-run", 0)
    panel = {"low": {"empty": first, "generated": first.copy()}}
    assert ranking(panel, ["empty", "generated"], "A-u")["choice"] is None
    result = compare(panel, rule_paths("empty", "generated"), matching_entry)["reselect_q_vs_keep_old_q"]
    assert result["missing_pairs"] == 1
    assert result["pairs"][0]["state"] == "conflicting_run_identity"
    assert count([first, first])["observed"] == 1
    summary = summarize(panel, rule_paths("empty", "generated"), matching_entry)
    assert summary["rules"]["reselect_q"]["observed"] == summary["unique_rule_runs"] == 0
