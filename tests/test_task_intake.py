from dataclasses import asdict, replace
from pathlib import Path

import pytest

from cap_harness.artifacts import atomic_json
from geoevo import open_actor, task_intake
from geoevo.experiments import ExperimentRequest
from geoevo.m3_supplement import read

CONFIG = Path(__file__).resolve().parents[1] / "configs/geoevo"
EXAMPLES = [
    ("open-compare", "open-task-development-v2", "development-bounded-spring-independent", "shallow"),
    ("retainer-compare", "retainer-development-independent", "development-independent", "short_release"),
]


@pytest.mark.parametrize(("comparison", "physical", "stage", "bounded"), EXAMPLES)
def test_offline_intake_uses_both_normal_slot_planners(comparison, physical, stage, bounded):
    result = task_intake.check(
        CONFIG / f"{comparison}.json", CONFIG / f"{physical}.json", stage, CONFIG / "open-actor.json",
    )
    assert result["archive_evidence"] is None
    assert result["initial_q"] == ("empty", bounded)
    assert result["common_parent"]["low"] == "feedback"
    assert len(result["physical_schedule"]) == 8
    assert set(map(len, result["comparison_common_schedule"].values())) == {8}
    assert {row["goal"] for row in result["physical_schedule"]} == {result["goal"]}
    assert {row["version"] for row in result["physical_schedule"]} == {result["task_version"]}


def test_comparison_cannot_bind_the_other_tasks_panel():
    with pytest.raises(ValueError, match="same task worker"):
        task_intake.check(
            CONFIG / "open-compare.json", CONFIG / "retainer-development-independent.json",
            "development-independent", CONFIG / "open-actor.json",
        )


def test_archive_rejects_same_slot_name_with_wrong_version_before_restoring(tmp_path, monkeypatch):
    def must_not_restore(*args, **kwargs):
        pytest.fail("A mismatched schedule must be rejected before archive restoration")

    monkeypatch.setattr(task_intake.frozen_run, "restore", must_not_restore)
    panel = read(CONFIG / "retainer-development-independent.json")
    stage = "development-independent"
    request = ExperimentRequest("existing-slot", goal="unload_carrier_pick_place", version="v1")
    atomic_json(tmp_path / "registration.json", {**panel, "active_stage": stage})
    atomic_json(tmp_path / "schedule.json", [asdict(replace(request, version="wrong-version"))])
    with pytest.raises(ValueError, match="goal, version or slots"):
        task_intake._archive_evidence(
            tmp_path, stage, panel, [request], request.slot, "geoevo.retainer_report",
        )


def test_synthetic_evidence_does_not_qualify_a_live_comparison():
    qualification = {"test_only": True, "passed_task_gate": True}
    assert not task_intake.open_compare._qualified(qualification, {"backend": open_actor.LIVE})
