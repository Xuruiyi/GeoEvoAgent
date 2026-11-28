from copy import deepcopy
from dataclasses import asdict
import json
from unittest.mock import Mock

import pytest

from geoevo.decision_window_b3 import CONFIG, _read_slot, review
from geoevo.decision_window_b3_score import (
    EXPECTED_MODEL,
    FIELDS,
    SUBSTEP_S,
    SUBSTEPS,
    score,
)
from geoevo.m3_supplement import read

BUTTON = (0.02, 0.007, 0.834)


def test_partial_schedule_cannot_shrink_the_registered_denominator(tmp_path):
    from geoevo.decision_window_b3 import _plan, _requests

    config = read(CONFIG)
    (tmp_path / "registration.json").write_text(json.dumps(config))
    rows = [asdict(row) for row in _plan(config)]
    (tmp_path / "schedule.json").write_text(json.dumps(rows[:-3]))
    with pytest.raises(ValueError, match="frozen registration"):
        _requests(tmp_path)


def _episode(*, boundary=0.015, settled=0.009, loaded=True, ended_clear=True, early_only=False):
    controls = []
    travel = slide = 0.0
    clocks = [i * SUBSTEP_S for i in range(4 * SUBSTEPS + 1)]
    for step in range(1, 5):
        integrations = []
        for substep in range(1, SUBSTEPS + 1):
            idx = (step - 1) * SUBSTEPS + substep
            old_travel, old_slide = travel, slide
            if step == 2 and substep == 10:
                slide = 0.076
            if early_only and step == 1 and substep == 11:
                travel = boundary
            if step == 3 and substep == 7:
                travel = boundary if not early_only else 0.008
            if step == 3 and substep == 8:
                travel = settled if not early_only else 0.008
            if step == 4 and substep == 5:
                travel = 0.0
            slide_touch = step == 2
            button_touch = (step == 3 and not early_only) or (step == 1 and early_only)
            grip_z = 1.04 if step == 4 and ended_clear else 1.0
            force = 2.0 if button_touch and loaded else 0.0
            integrations.append([
                clocks[idx - 1], clocks[idx], old_slide, old_travel, slide, travel,
                slide_touch, button_touch, force, grip_z,
            ])
        controls.append({"step": step, "integrations": integrations})
    initial = {"step": 0, "time_s": 0.0, "slider_travel_m": 0.0, "button_travel_m": 0.0}
    final = {"step": 4, "time_s": clocks[-1], "slider_travel_m": slide, "button_travel_m": travel,
             "slider_contact": False, "button_contact": False, "hand_world_z_m": grip_z}
    old_complete = ended_clear and not early_only and settled >= 0.009
    old = {"initial": initial, "endpoint_success": old_complete, "final": {
        "first_open_step": 2, "first_button_contact_step": 1 if early_only else 3,
        "first_press_after_open_step": 3 if not early_only and settled >= 0.009 else None,
        "slider_contact_steps": 1, "button_contact_steps": 1,
        "button_peak_travel_after_open_m": 0.0 if early_only else settled,
        "button_travel_m": 0.0, "slider_travel_m": 0.076, "slider_open": True,
        "slider_contact": False, "button_contact": False, "hand_world_z_m": grip_z,
        "hand_clear": ended_clear, "button_required_travel_m": 0.009,
        "successor_complete": old_complete,
    }}
    native = {
        "errors": [], "fields": list(FIELDS), "initial": initial, "final": final,
        "model": {**EXPECTED_MODEL, "button_qpos_address": 10, "slider_qpos_address": 9,
                  "button_world_origin_m": [*BUTTON[:2], BUTTON[2] - 0.005]},
    }
    return native, controls, 4, old


def test_inclusive_metre_boundaries_and_original_scoring():
    scored = score(*_episode(boundary=0.009), button_position=BUTTON)
    assert scored["new_endpoint_success"] is True
    assert scored["peak_loaded_travel_after_open_m"] == 0.009
    assert scored["first_open"]["substep"] == 10
    assert scored["first_9mm"]["substep"] == 8
    assert scored["terminal_clearance_began"]["step"] == 4
    assert scored["integrations"] == 100
    scored = score(*_episode(), button_position=BUTTON)
    assert scored["peak_travel_m"] == 0.015
    assert scored["first_overtravel"] is None
    below = score(*_episode(boundary=0.008999999, settled=0.008999999), button_position=BUTTON)
    assert below["new_endpoint_success"] is False
    assert below["first_9mm"] is None


def test_overtravel_latched_when_control_endpoint_has_returned():
    scored = score(*_episode(boundary=0.015000001), button_position=BUTTON)
    assert scored["old_endpoint_success"] is True
    assert scored["new_endpoint_success"] is False
    assert scored["first_overtravel"]["substep"] == 7
    assert scored["original_control_step"]["button_peak_travel_after_open_m"] == 0.009
    early = score(*_episode(boundary=0.01501, early_only=True), button_position=BUTTON)
    assert early["first_overtravel"]["step"] == 1
    assert early["first_9mm"] is None


@pytest.mark.parametrize("episode", [{"loaded": False}, {"early_only": True}, {"ended_clear": False}])
def test_needs_loaded_press_after_opening_and_terminal_clearance(episode):
    scored = score(*_episode(**episode), button_position=BUTTON)
    assert scored["new_endpoint_success"] is False


def test_detached_terminal_contact_disagrees_with_v6_cached_clearance():
    native, controls, steps, original = _episode()
    native["final"]["button_contact"] = True
    scored = score(native, controls, steps, original, button_position=BUTTON)
    assert scored["old_endpoint_success"] is True
    assert scored["terminal_clearance_began"] is None
    assert scored["new_endpoint_success"] is False


@pytest.mark.parametrize(("defect", "message"), [
    ("drop_control", "missing or extra control"),
    ("drop_integrator", "missing, extra, or unordered integrations"),
    ("skip_clock", "discontinuous physics clock"),
    ("invalid_contact", "missing native travel, contact, or time"),
    ("wrong_spring", "differs from v6"),
    ("wrong_old_endpoint", "disagrees with original v6"),
])
def test_missing_or_incompatible_readback_is_unresolved(defect, message):
    native, controls, steps, original = _episode()
    native = deepcopy(native)
    if defect == "drop_control":
        controls.pop()
    elif defect == "drop_integrator":
        controls[1]["integrations"].pop()
    elif defect == "skip_clock":
        controls[1]["integrations"][3][0] += 0.001
    elif defect == "invalid_contact":
        controls[1]["integrations"][3][7] = None
    elif defect == "wrong_spring":
        native["model"]["button_stiffness_n_per_m"] = 90.0
    else:
        original["final"]["first_open_step"] = 3
    with pytest.raises(ValueError, match=message):
        score(native, controls, steps, original, button_position=BUTTON)


def test_frozen_explicit_order_and_stop_after_one_failed_receipt(monkeypatch):
    from geoevo import decision_window_b3 as b3

    plan = [Mock(slot=f"{seed}-{q}", seed=seed, q=q) for seed, paths in read(CONFIG)["order"] for q in paths]
    monkeypatch.setattr(b3, "_requests", lambda root: plan)
    outcomes = [{"slot": r.slot, "seed": r.seed, "q": r.q, "status": "not_started"} for r in plan]
    monkeypatch.setattr(b3, _read_slot.__name__, lambda root, request: outcomes[plan.index(request)])
    assert review(None)["next_slot"] == "39101-nudge"
    outcomes[0].update(status="unresolved", failure="readback missing")
    result = review(None)
    assert result["next_slot"] is None
    assert result["disposition"] == "closed_unresolved"
    assert result["states"]["not_started"] == 11


@pytest.mark.parametrize(("old_cost", "old_contact", "next_slot"), [
    (105, 21, "39102-B3-A-q"),
    (104, 21, None),
    (105, 20, None),
])
def test_trio_requires_both_cost_and_strict_first_contact_gates(
    monkeypatch, old_cost, old_contact, next_slot,
):
    from geoevo import decision_window_b3 as b3

    plan = [Mock(slot=f"{seed}-{q}", seed=seed, q=q) for seed, paths in read(CONFIG)["order"] for q in paths]
    outcomes = [{"slot": r.slot, "seed": r.seed, "q": r.q, "status": "not_started"} for r in plan]
    for row, cost, touch in zip(outcomes[:3], (100, old_cost, 110), (20, old_contact, 22), strict=True):
        row.update(status="pass", cost={"steps_executed": cost},
                   score={"first_button_contact": {"step": touch}})
    monkeypatch.setattr(b3, "_requests", lambda root: plan)
    monkeypatch.setattr(b3, "_read_slot", lambda root, request: outcomes[plan.index(request)])
    monkeypatch.setattr(b3, "_matched_entry", lambda root, rows: True)
    result = review(None)
    assert result["next_slot"] == next_slot
    assert result["layout_comparisons"][0]["passed"] is (next_slot is not None)
