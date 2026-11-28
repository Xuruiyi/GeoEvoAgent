"""D1 generation and CaP motion share the worker's original reset."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from geoevo import first_program_worker as d1
from geoevo.experiments import ExperimentRequest
from geoevo.m3_supplement import read


def test_d1_offline_worker_grounds_and_closes_two_original_attempts(tmp_path):
    root = tmp_path / "d1"
    report = d1.exercise(root, d1.FIXTURE_SOURCE)
    assert report["first_states"] == {"success": 1, "execution_failure": 1}
    left = report["requests"]["with-effects"]["first"]
    baseline = report["requests"]["whole-program"]["first"]
    assert left["source_run_ids"] == baseline["source_run_ids"]
    assert left["submission"] == left["generation"]["dispatch"]
    assert (root / "provider" / f"{left['submission']}.lookup.json").is_file()
    context = read(Path(left["context"]))
    assert "public_effect" in context["source_experience"]["rows"][0]
    assert "public_effect" not in read(Path(baseline["context"]))["source_experience"]["rows"][0]
    execution = left["execution"]
    pair = read(Path(execution["pair"]))
    gate = read(Path(execution["first_command_gate"]))
    assert gate["initial_observation"] == pair["public_samples"]["reset"] == context["initial_observation"]
    assert gate["step"] == 0
    assert any("entry_joints[-1]" in line for line in left["generated_code"]["new_lines"])
    executed = left["generated_code"]["executed_new_line_numbers"]
    assert executed and set(executed) <= set(pair["prepared_program_lines_executed"])
    assert report["provider"]["measured"] == {"calls": 2, "input": 24_000, "output": 12_400}
    target = execution["first_action"]["arms"]["primary"]["target"]["$array_inline"]
    assert target[-1] == pytest.approx(context["initial_observation"]["joint_positions_rad"][-1] + .010)
    assert execution["scoring_version"] == d1.SCORING_VERSION
    assert execution["native_score"]["successor_success"] is True
    assert report["requests"]["with-effects"]["d2"] == []
    assert report["project_actual"]["simulator_starts"] == 0
    assert d1.advance(root, "with-effects") == left
    assert d1.settle(root, close=True)["status"] == "closed"
    assert d1.report(root) == report


def test_d1_native_preflight_records_specific_missing_contract():
    result = d1.preflight(read(Path("configs/geoevo/d1-workorder-preflight.json")))
    assert result["hard_gate"] == "authorization_required"
    assert not result["eligible"]
    assert not result["qualified_source_contexts_available"]
    assert set(result["provider"]["documented_gaps"]) == {"input", "output", "entries", "recovery"}
    assert all(not row["parent_has_complete_route"] and row["reference"] is None for row in result["requests"].values())


@pytest.mark.parametrize("role", d1.CONTEXT_ROLES)
def test_native_d1_model_projection_is_public_for_all_roles(role, tmp_path, monkeypatch):
    spec = read(Path("outputs/v3-batch6/downstream/final/d1-spec.json"))
    assignment = next(request for request in spec["requests"] if spec["context_by_slot"][request["slot"]] == role)
    request = ExperimentRequest.from_dict(assignment)
    spec["public_api"] = d1.PUBLIC_API
    spec["references"][request.slot] = [{"receipt": "host-reference-receipt", "archive": "host-reference-program"}]
    spec["contexts"][role]["rows"] = [] if role == "no-persistent-experience" else [{"run_id": "public-source"}]
    sample = {"joint_positions_rad": [0.1] * 7}
    view = {"camera": "retainer_sideview", "timestamp_s": 0}
    monkeypatch.setattr(d1, "read_public_sample", lambda _obs: sample)
    monkeypatch.setattr(d1, "_side_reset", lambda _root: view)

    class ProjectionCaptured(Exception):
        pass

    def capture(root, slot, prompt, **_):
        assert (root, slot) == (tmp_path, request.slot)
        projection = json.loads(prompt)
        assert projection["initial_observation"] == sample and projection["initial_side_view"] == view
        assert projection["source_experience"] == spec["contexts"][role]
        assert projection["public_workorder"] == request.workorder
        assert "host-reference" not in prompt
        assert "source-run" in projection["instruction"]
        raise ProjectionCaptured

    monkeypatch.setattr(d1.open_actor, "register", capture)
    with pytest.raises(ProjectionCaptured):
        d1._on_first_observation(tmp_path, spec, request, tmp_path, None,
                                 SimpleNamespace(root=tmp_path, step_count=0))
