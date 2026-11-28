"""Regressions for the frozen retainer readout cutoff."""

import pytest

from geoevo.retainer_report import _frozen_threshold, _threshold_evidence


def test_threshold_evidence_rejects_recentered_readings():
    """A new midpoint clears both clusters while the frozen cutoff does not."""
    readings = [
        {"seed": 1, "retained_public_m": 0.037, "returning_public_m": 0.012},
        {"seed": 2, "retained_public_m": 0.039, "returning_public_m": 0.013},
    ]
    evidence = _threshold_evidence(readings, 0.017, "registration.json#criteria.public_threshold_m")

    refitted_midpoint = (0.037 + 0.013) / 2
    assert min(0.037 - refitted_midpoint, refitted_midpoint - 0.013) > evidence["response_resolution_m"]
    assert evidence["public_threshold_m"] == 0.017
    assert evidence["response_resolution_m"] == 0.006
    assert evidence["response_within_condition_range_m"] == pytest.approx({
        "retained": 0.002, "returning": 0.001,
    })
    assert evidence["public_threshold_margin_m"] == pytest.approx({
        "retained": 0.020, "returning": 0.004,
    })
    assert evidence["public_threshold_margin_passed"] is False


def test_threshold_evidence_uses_within_condition_range_above_resolution_floor():
    """The less repeatable condition sets the operational resolution."""
    readings = [
        {"seed": 1, "retained_public_m": 0.029, "returning_public_m": 0.0},
        {"seed": 2, "retained_public_m": 0.038, "returning_public_m": 0.006},
    ]
    evidence = _threshold_evidence(readings, 0.017, "frozen-source/reference.py#indexed_successor")

    assert evidence["response_resolution_m"] == pytest.approx(0.009)
    assert evidence["public_threshold_margin_m"] == pytest.approx({
        "retained": 0.012, "returning": 0.011,
    })
    assert evidence["public_threshold_margin_passed"] is True


def test_threshold_comes_from_registration_or_frozen_policy(tmp_path):
    """Use the registered value or the legacy policy literal without executing archived code."""
    assert _frozen_threshold(tmp_path, {}) == (None, None)
    assert _frozen_threshold(tmp_path, {"public_threshold_m": 0.017}) == (
        0.017, "registration.json#criteria.public_threshold_m",
    )
    frozen = tmp_path / "frozen-source"
    frozen.mkdir()
    (frozen / "reference.py").write_text(
        'raise RuntimeError("Executable program must not run")\n\n'
        'def indexed_successor(report):\n'
        '    response = report["response"]\n'
        '    return report["selected_q"] == "empty" or response is None or response >= 0.017\n',
        encoding="utf-8",
    )

    assert _frozen_threshold(tmp_path, {}) == (0.017, "frozen-source/reference.py#indexed_successor")
    with pytest.raises(ValueError, match="differs from the frozen indexed control"):
        _frozen_threshold(tmp_path, {"public_threshold_m": 0.025})
