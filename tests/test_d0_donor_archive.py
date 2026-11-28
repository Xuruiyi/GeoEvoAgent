"""Offline fixture tests for independent D0 plan readback and slot accounting."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from geoevo.d0_preflight import FIXTURE, fixture
from geoevo.donor_archive import REPO


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _cli(directory, *flags):
    result = subprocess.run(
        [sys.executable, "-m", "geoevo.donor_archive", "fixture", str(directory), *flags],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


@pytest.fixture
def synthetic_d0(tmp_path):
    directory = tmp_path / "synthetic-d0"
    directory.mkdir()
    for role in ("initial", "donor"):
        (directory / f"{role}.py").write_text(f"# synthetic D0 {role}\n", encoding="utf-8")
    _write(
        directory / "reference.json",
        {
            "evidence_grade": FIXTURE,
            "layout": "reference-1",
            "task_success": True,
            "constraints": [],
        },
    )
    spec = {
        "evidence_grade": FIXTURE,
        "factor": "physical_condition",
        "layouts": ["layout-1", "layout-2"],
        "baseline": {
            "physical_condition": 5,
            "interactive_geometry": "flat",
            "true_successor": "clear",
        },
        "target": {
            "physical_condition": 8,
            "interactive_geometry": "flat",
            "true_successor": "clear",
        },
        "exclusions": {"training": ["train-1"], "seen": ["seen-1"], "formal": ["reserved-1"]},
        "qualification": {
            "independent_reference": {"layout": "reference-1", "receipt": "reference.json"},
            "public_input": "fixture public force",
            "resolution": "0.1 synthetic units",
            "native_success_rule": "synthetic complete endpoint",
            "native_constraint_rule": "synthetic physical travel",
        },
        "programs": {
            role: {"file": f"{role}.py", "version": f"fixture-{role}-1"}
            for role in ("initial", "donor")
        },
        "limits": {"steps": 100, "timeout_s": 30},
        "meaningful_steps": 5,
        "stop_rule": "fixture stops after four assignments",
        "goal": "fixture_complete",
        "api": "fixture-api",
        "entry": "closed",
        "scoring": {"legacy": "fixture-original", "physical": "fixture-constraint"},
    }
    _write(directory / "fixture.json", spec)
    return directory, spec


def test_fixture_plan_and_terminal_aggregation_are_independent_processes(synthetic_d0):
    directory, _ = synthetic_d0
    plan = _cli(directory, "--plan-only")
    _write(directory / "plan.json", plan)
    assert plan["fixed_order"] == ["initial", "donor"]
    assert plan["denominator"] == 4
    assert len({slot["reset_id"] for slot in plan["slots"]}) == 4
    for n, slot in enumerate(plan["slots"][:3]):
        _write(
            directory / f"receipt-{n}.json",
            {
                **slot,
                **{key: plan[key] for key in ("goal", "api", "entry", "scoring", "target")},
                "evidence_grade": FIXTURE,
                "run_id": f"fixture-run-{n}",
                "run": f"fixture-runs/{n}",
                "task_success": n != 1,
                "constraints": ["fixture-limit"] if n == 1 else [],
                "steps": 20 + n,
                "public_calls": 2,
                "simulator_s": 1 + n,
                "wall_s": 2,
            },
        )
    duplicate = directory / "receipt-alias.json"
    duplicate.write_bytes((directory / "receipt-0.json").read_bytes())
    _write(
        directory / "receipt-index.json",
        {
            "evidence_grade": FIXTURE,
            "receipts": ["receipt-0.json", duplicate.name, "receipt-1.json", "receipt-2.json"],
        },
    )
    report = _cli(directory)
    assert report["evidence_grade"] == FIXTURE
    assert report["states"] == {"success": 2, "valid_failure": 1, "missing": 1}
    assert report["unique_native_runs"] == 3
    assert report["repeated_native_indexes"] == 1
    assert report["unique_native_cost"]["steps"] == 63
    assert report["planned_pairs"] == 2
    assert report["matched_pairs"] == 1
    assert report["pairs"][0]["delta_donor_minus_initial_steps"] == 1
    assert report["real_usage"] == {"physical_launches": 0, "model_entries": 0}


def test_fixture_rejects_extra_factor_and_excluded_layout(synthetic_d0):
    directory, spec = synthetic_d0
    spec["target"]["true_successor"] = "changed"
    _write(directory / "fixture.json", spec)
    with pytest.raises(ValueError, match="Exactly the nominated factor"):
        fixture(directory, plan_only=True)
    spec["target"]["true_successor"] = spec["baseline"]["true_successor"]
    spec["layouts"][0] = spec["exclusions"]["formal"][0]
    _write(directory / "fixture.json", spec)
    with pytest.raises(ValueError, match="excluded fixture layout"):
        fixture(directory, plan_only=True)
