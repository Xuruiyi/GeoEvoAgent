from dataclasses import asdict, replace
import json
import sys

import pytest

from cap_harness.api import CapApi
from cap_harness.contracts import TaskContext
from geoevo import alignment_task, experiments, retainer_task, task_intake
from geoevo.experiments import ExperimentRequest
from geoevo.workorder import bind_workorder


@pytest.mark.parametrize(("worker", "goal", "condition"), [
    (alignment_task, "alignment_position", "positive"),
    (retainer_task, retainer_task.GOAL, "returning"),
])
def test_workorder_reaches_existing_worker_and_public_api(tmp_path, monkeypatch, worker, goal, condition):
    order = bind_workorder(worker.WORKER_MODULE, goal)
    order["instruction"] = "Operator's original instruction"
    order["field_sources"]["targets"] = "structured_input"

    def execute(request, case_dir, *, task, adapter_factory, public_workorder, **options):
        assert request.workorder == public_workorder == order
        assert request.seed == 320 and request.condition == condition
        assert case_dir == tmp_path
        adapter = adapter_factory(None, max_steps=request.max_steps, goal=request.goal,
                                  condition=request.condition, public_workorder=public_workorder)
        adapter._task_context = TaskContext(task.suite_name, task.task_id, task.task_name,
                                            task.language, task.family)
        metadata = CapApi(adapter).get_task_context().metadata
        assert metadata["public_workorder"] == order
        assert {"seed", "condition", "partition", "scorer"}.isdisjoint(metadata)
        if worker is alignment_task:
            assert metadata["workorder"]["goal"] == goal

    def run(request, source, output_root, *, worker_module):
        assert worker_module == worker.WORKER_MODULE
        assert source == "pass"
        assert (request.version, request.max_steps, request.timeout_s) == (
            worker.VERSION, worker.MAX_STEPS, worker.TIMEOUT_S,
        )
        (output_root / "request.json").write_text(json.dumps(request.to_dict()), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", [worker_module, "--worker", "--output-root", str(output_root)])
        worker.main()
        return {"status": "fixture"}

    monkeypatch.setattr(worker, "execute_episode", execute)
    monkeypatch.setattr(experiments, "run", run)
    result = task_intake.dispatch_workorder(worker.WORKER_MODULE, order, "pass", tmp_path,
                                             slot="example", seed=320, condition=condition)
    assert result == {"status": "fixture"}


@pytest.mark.parametrize(("change", "message"), [
    (("objects", "datum", "red_green_workpiece"), "objects binding"),
    (("reference", "role", "receiver"), "reference binding"),
    (("targets", 0, "unit", "mm"), "targets binding"),
    (("successor", "destination", "datum"), "successor binding"),
])
def test_intake_rejects_ambiguous_roles_references_units_and_successors(change, message):
    order = bind_workorder(alignment_task.WORKER_MODULE, "alignment_position")
    row = order
    for key in change[:-2]:
        row = row[key]
    row[change[-2]] = change[-1]
    with pytest.raises(ValueError, match=message):
        task_intake.workorder_request(alignment_task.WORKER_MODULE, order, slot="example", condition="positive")


def test_request_roundtrips_both_wire_formats():
    legacy = ExperimentRequest("old-slot", goal="alignment_yaw", condition="negative")
    old_fields = asdict(legacy)
    assert "workorder" not in old_fields
    assert ExperimentRequest.from_dict(old_fields).to_dict() == old_fields
    order = bind_workorder(alignment_task.WORKER_MODULE, legacy.goal)
    with pytest.raises(ValueError, match="same goal"):
        task_intake.workorder_request(alignment_task.WORKER_MODULE, order, **{**old_fields, "goal": "alignment_position"})
    request = task_intake.workorder_request(alignment_task.WORKER_MODULE, order, **old_fields)
    assert request.to_dict() == {**old_fields, "workorder": order}
    copy = ExperimentRequest.from_dict(json.loads(json.dumps(request.to_dict())))
    assert copy == request
    assert replace(copy, slot="next-slot").workorder == order
    order["instruction"] = "Modified after binding"
    assert copy.workorder["instruction"] != order["instruction"]
