"""Gate access evidence uses executed phases and preserves the original denominator."""

from geoevo import gate_access_report as report


def _tool(phase, end_step, steps):
    return {"phase": phase, "end_s": end_step / 20, "steps": steps}


def _pad_contact(step):
    return {"step": step, "other_geom": "handle_tab", "gripper_surface": "fingerpad",
            "normal_force_n": 4.0}


def test_red_contact_during_withdrawal_cannot_establish_planned_push():
    waypoints = {row["phase"]: row for row in (
        _tool("inline_push", 20, 5), _tool("inline_unload", 25, 5), _tool("inline_lift", 32, 7),
    )}
    samples = {step: {"gate_handle_m": travel, "chute_rad": 0}
               for step, travel in ((15, 0.0), (20, 0.0), (32, .018))}
    readings = {"inline": {"clear_s": 32 / 20, "pre_handle_m": (0.0, 0.0, 0.0),
                           "clear_handle_m": (.017, 0.0, 0.0)}}
    withdrawal = _pad_contact(21)
    row = report._stroke("inline", waypoints, samples, [withdrawal], readings)
    assert row["first_planned_fingerpad_contact"] is None
    assert row["first_withdrawal_target_contact"] == withdrawal
    assert row["slide_loaded_m"] == 0.0
    assert row["slide_clear_m"] == .018
    assert row["public_clear_delta_m"] == .017


def test_entry_requires_stop_before_actual_departure():
    criteria = {"red_loaded_m": .01, "red_retained_m": .006, "public_red_m": .006,
                "stopper_m": -.039, "release_m": .039 / 1.45}
    row = {
        "design": ["empty", "back_first"], "termination": "program_completed",
        "constraints": [], "state": "undetermined_failure",
        "strokes": {
            "inline": {"first_planned_fingerpad_contact": {"step": 3, "substep": 1},
                       "slide_before_m": 0.0, "slide_loaded_m": -.016,
                       "slide_clear_m": -.012, "public_clear_delta_m": -.013,
                       "public": {"clear_chute_y_delta_m": -.018, "clear_s": .4}},
            "release": {"first_planned_fingerpad_contact": {"step": 9, "substep": 2},
                        "slide_before_m": 0.0, "slide_loaded_m": .040},
        },
        "host_events": {
            "stopper_cleared": {"step": 11, "substep": 4, "stopper_m": -.040},
            "support_departure": {"step": 11, "substep": 6},
        },
    }
    assert report._entry(row, criteria)["entry_qualified"]
    row["strokes"]["inline"]["public"]["clear_s"] = .5
    assert not report._entry(row, criteria)["entry_qualified"]
    row["strokes"]["inline"]["public"]["clear_s"] = .4
    row["host_events"]["support_departure"]["substep"] = 2
    assert report._entry(row, criteria)["first_failed_check"] == "ordered_support_departure"


def test_recovery_intent_cannot_make_wrong_branch_attributable():
    row = {
        "state": "physical_failure", "actual_branch": "other",
        "host_events": {"stopper_cleared": {}, "support_departure": {"chute_rad": -.35},
                        "guided": {}, "passed_fork": {}},
        "strokes": {"release": {"first_planned_fingerpad_contact": {"step": 12}}},
        "physical_violations": {}, "recovery": {"executed": True, "physically_lifted": False},
    }
    assert not report._target_physical_miss(row)
    row["recovery"]["physically_lifted"] = True
    assert report._target_physical_miss(row)


def test_missing_strong_controls_cannot_be_an_independent_panel():
    rows = [
        {"seed": seed, "condition": condition, "state": "complete", "design": ["probe_forward", "reference"]}
        for seed in (1, 2) for condition in report.CONDITIONS
    ]
    rows += [{"seed": seed, "condition": "linked", "state": "physical_failure",
              "design": ["empty", "strong"]} for seed in (1, 2)]
    assert report._independent(rows, 0.0, .006)[0] == "closed_incomplete_control_panel"
    assert report._solvability(rows)[0] == "closed_incomplete_control_panel"


def test_timing_wave_needs_both_linkages_matched_and_its_assigned_direction(tmp_path, monkeypatch):
    rows = [
        {"slot": str(i), "seed": 1, "condition": group, "state": "complete", "verified": True,
         "receipt": "receipt.json", "design": ["empty", "forward_first"],
         "entry": {"entry_qualified": True, "direction": 1}}
        for i, group in enumerate(report.CONDITIONS)
    ]
    spec = {"id": "fixture", "active_stage": "development-entry", "diagnostic_wave": 1}
    pairs = [{"matched": True}]
    monkeypatch.setattr(report, "_read_panel", lambda panel: (spec, rows, pairs))
    assert report.report(tmp_path)["disposition"] == "timing_wave_qualified"
    spec["diagnostic_wave"] = 2
    assert report.report(tmp_path)["disposition"] == "closed_entry_insufficient"
    spec["diagnostic_wave"] = 1
    pairs[0]["matched"] = False
    assert report.report(tmp_path)["disposition"] == "closed_entry_match_unverified"
