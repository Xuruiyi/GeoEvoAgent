"""Offline D1/D2 acceptance over the first-batch directional retainer evidence."""

from pathlib import Path

import pytest

from geoevo import first_program
from geoevo.m3_supplement import read

SOURCE = Path("outputs/v3-workorders/directional-fixture/report.json")


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    root = tmp_path_factory.mktemp("first-program") / "exercise"
    return root, first_program.exercise(root, SOURCE)


def test_d1_frozen_context_original_identity_and_new_control(archive):
    root, report = archive
    pending = read(root / "submission-pending.json")
    first = report["requests"]["first-program"]["first"]
    recovered = read(root / "recovered-first.json")
    submission = pending["submission"]
    assert pending["state"] == "generation_pending"
    assert pending["execution"] is None
    assert recovered == first
    assert first["submission"] == first["generation"]["dispatch"] == submission
    assert first["generation"]["entered_calls"] == 1
    assert read(root / "provider" / f"{submission}.lookup.json") == {"submission": submission}

    context = read(Path(first["context"]))
    assert context["mode"] == "D1"
    assert "target_feedback" not in context
    assert "seed" not in context and "condition" not in context
    assert len(context["source_experience"]["rows"]) == 4

    execution = first["execution"]
    assert first["state"] == "execution_failure"
    assert execution["verified"]
    assert execution["failure_reason"] == "opening_not_retained"
    gate = read(Path(execution["first_command_gate"]))
    assert gate["step"] == 0
    assert gate["initial_observation"] == context["initial_observation"]
    first_target = execution["first_action"]["arms"]["primary"]["target"]["$array_inline"]
    assert first_target[-1] == pytest.approx(context["initial_observation"]["joint_positions_rad"][-1] + .010)
    assert Path(execution["program"]).read_bytes() == Path(first["frozen_program"]).read_bytes()


def test_invalid_output_occupies_d1_slot_and_d2_is_separately_settled(archive):
    root, report = archive
    invalid = report["requests"]["invalid-program"]["first"]
    assert report["registered_first_slots"] == 2
    assert report["first_states"] == {"execution_failure": 1, "compilation_failure": 1}
    assert invalid["state"] == "compilation_failure"
    assert "Import of 'os'" in invalid["compilation"]["error"]
    assert invalid["generation"]["entered_calls"] == 1
    assert invalid["execution"] is None and invalid["frozen_program"] is None
    assert not (root / "execution/invalid-program").exists()

    denials = read(root / "d2-denials.json")
    assert set(denials) == {"feedback_without_grant", "retry_without_grant"}
    request = report["requests"]["first-program"]
    first = request["first"]
    retry, = request["d2"]
    grant = request["d2_permission"]
    assert retry["state"] == "success"
    assert retry["generation"]["entered_calls"] == 1
    assert grant["retries"] == 1 and grant["feedback_writes"] is True
    feedback = read(root / "d2/first-program/feedback-0.json")
    assert feedback["native_run_id"] == first["execution"]["run_id"]
    assert "host_evaluation" not in feedback["public"]
    assert read(Path(retry["context"]))["target_feedback"] == feedback["public"]
    assert retry["submission"] != first["submission"]
    assert retry["execution"]["run_id"] != first["execution"]["run_id"]
    assert retry["execution"]["actual_u"] == "B"
    assert read(root / "recovered-first.json") == first
    assert first_program.report(root) == report

    measured = report["fixture_provider"]["measured"]
    assert measured == {"calls": 3, "input": 36_000, "output": 18_600}
    assert report["fixture_provider"]["inflight_upper"] == dict.fromkeys(measured, 0)
    assert report["fixture_execution"]["native_runs"] == 2
    assert report["fixture_execution"]["steps"] == first["execution"]["steps"] + retry["execution"]["steps"]
    assert report["project_actual"] == {
        "simulator_starts": 0, "model_entries": 0, "probes": 0, "real_robot_runs": 0,
        "paid_resources": 0, "model_usage": {"input": 0, "output": 0},
    }


def test_resuming_same_attempt_reads_terminal_without_provider_entry(archive):
    root, report = archive

    def unexpected(*_args, **_kwargs):
        pytest.fail("A terminal attempt must not call the provider")

    first = report["requests"]["first-program"]["first"]
    assert first_program.advance(root, "first-program", unexpected) == first
    assert first_program.advance(root, "invalid-program", unexpected)["state"] == "compilation_failure"
    with pytest.raises(ValueError, match="independently registered limit"):
        first_program.advance(root, "first-program", unexpected, retry=2)
