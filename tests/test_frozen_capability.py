from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cap_harness.artifacts import atomic_json
from geoevo import frozen_button, frozen_delivery, m3_compare, open_budget
from geoevo import frozen_capability as frozen
from geoevo.experiments import ExperimentRequest
from geoevo.m3_supplement import read


def _loaded(tmp_path, *, fallback=False):
    item = frozen.lookup(
        "slider-button", "open_press", "slider-spring-button-v6", fallback_parent=fallback,
    )
    request = ExperimentRequest(
        "known-slot", q="empty" if fallback else "B1-A-q",
        u="feedback" if fallback else "B1-A-u", version=item.version, goal=item.goal,
    )
    return frozen.LoadedCapability(
        item, "result = {}\n", tmp_path / "source.py", {}, (), {}, (),
        tmp_path / "source-request.json", asdict(request),
    )


def test_successor_and_version_must_match_public_task():
    with pytest.raises(frozen.CapabilityError, match=r"incompatible successor.*hand_clear"):
        frozen.lookup("slider", "open_clear", "slider-rgbd-v1", successor="press_button_and_clear")
    with pytest.raises(frozen.CapabilityError, match=r"incompatible version.*parent-1"):
        frozen.lookup("slider", "open_clear", "slider-rgbd-v1", version="candidate-1")


@pytest.mark.parametrize(("goal", "api"), [(None, "slider-rgbd-v1"), ("open_clear", None)])
def test_python_lookup_requires_both_public_bindings(goal, api):
    with pytest.raises(frozen.CapabilityError, match="incompatible"):
        frozen.lookup("slider", goal, api)


def test_explicit_parent_requires_its_own_tested_host_profile(tmp_path):
    loaded = _loaded(tmp_path, fallback=True)
    with pytest.raises(frozen.CapabilityError, match=r"incompatible host profile.*known-parent"):
        frozen.host_request(loaded)
    assert frozen.host_request(loaded, "known-parent").version == "common-parent"
    assert frozen.lookup("slider-button", "open_press", "slider-spring-button-v6",
                         version="common-parent", fallback_parent=True) == loaded.capability


def test_bounded_button_has_a_separate_goal_and_explicit_ordinary_control():
    scope = ("slider-button", "open_press_release_9_to_15mm", frozen_button.API)
    assert frozen.lookup(*scope).version == frozen_button.LONG
    c = frozen.lookup(*scope, version=frozen_button.ORDINARY_C, condition="button-high")
    assert c.version == frozen_button.ORDINARY_C
    assert c.scoring == "button-qualification-integrated-v1"
    with pytest.raises(frozen.CapabilityError, match="incompatible goal"):
        frozen.lookup("slider-button", "open_press", frozen_button.API)
    with pytest.raises(frozen.CapabilityError, match="condition"):
        frozen.lookup(*scope, condition="unconfirmed-stiffness")
    with pytest.raises(frozen.CapabilityError, match="parent"):
        frozen.lookup(*scope, fallback_parent=True)
    old = frozen.lookup("slider-button", "open_press", "slider-spring-button-v6")
    assert old.version == "routed-B1-A-q-B1-A-u"


def test_bounded_button_runs_return_the_original_receipt_only(tmp_path, monkeypatch):
    item = frozen.lookup("slider-button", "open_press_release_9_to_15mm", frozen_button.API)
    request = ExperimentRequest("registered-original", version=item.api, goal=item.goal)
    loaded = frozen.LoadedCapability(item, "", tmp_path / "source.py", {}, (), {}, (),
                                    tmp_path / "request.json", asdict(request))
    monkeypatch.setattr(frozen, "_dispatch", lambda *args, **kwargs: pytest.fail("unexpected physical dispatch"))

    def original(_, archive, request_id):
        if archive != frozen_button.ARCHIVE or request_id != request.slot:
            raise frozen.CapabilityError("missing original")
        return {"receipt": {"run_id": "original"}}

    monkeypatch.setattr(frozen_button, "read_result", original)
    assert frozen.execute(loaded, frozen_button.ARCHIVE, request_id=request.slot) == {"run_id": "original"}
    with pytest.raises(frozen.CapabilityError, match="Register a bounded button host request"):
        frozen.execute(loaded, tmp_path, request_id="unknown")


def test_bounded_button_dispatch_wraps_exact_original_worker(tmp_path, monkeypatch):
    item = frozen.lookup("slider-button", "open_press_release_9_to_15mm", frozen_button.API)
    loaded = frozen.load(item)
    batch = tmp_path / "batch"
    parent = frozen_button.ARCHIVE / "budget.json"
    opening = open_budget.closed_project_balance(read(parent))
    config = read(frozen_button.ARCHIVE / "registration.json")
    atomic_json(batch / open_budget.CONFIG, {
        "id": "offline-button-wrapper-test", "physical_allocation": {"registered": 1}, "evidence_class": "native",
        "parent_settlement": str(parent), "project_remaining_at_start": opening,
        "formal_excluded_seeds": config["formal_excluded_seeds"],
        "backend_environment": config["backend_environment"], "limits": {"physical_launches": 1},
    })
    request = frozen.make_request(loaded, "fixture-slot", layout=123, condition="button-low", entry=frozen_button.ENTRY)
    reg = frozen.register_requests(loaded, batch, [request], entry=frozen_button.ENTRY, scoring=item.scoring)
    assert reg["requests"][request.slot]["assignment"] == request.to_dict()
    calls = []

    def intercept_episode(actual_request, case, **arguments):
        assert arguments["task"].camera_names == frozen_button.qualification.policy.STOP_CAMERAS
        assert arguments["save_public_entry"]
        assert arguments["save_public_stages"] == frozen_button.qualification.policy.PUBLIC_SNAPSHOTS
        calls.append((actual_request, case))

    def offline_launcher(args, environment, *, payload, lock_fd):
        assert args[0] == "-c" and "from geoevo.experiments" in args[1]
        assert environment["MUJOCO_GL"] == "osmesa" and lock_fd is not None
        assignment, source, output, worker = json.loads(payload)
        assert worker == frozen_button.qualification.WORKER
        case = Path(output) / assignment["slot"]
        atomic_json(case / "request.json", assignment)
        (case / "program.py").write_text(source, encoding="utf-8")
        frozen_button.qualification._worker(case)
        receipt = {**assignment, "worker_module": worker, "run_id": None, "status": "worker_error"}
        atomic_json(case / "receipt.json", receipt)
        return receipt

    monkeypatch.setattr(frozen_button.qualification.experiments, "execute_episode", intercept_episode)
    monkeypatch.setattr(frozen_button, "_call", offline_launcher)
    with pytest.raises(frozen.CapabilityError, match="separately bound deployment approval"):
        frozen.execute(loaded, batch, request_id=request.slot)
    assert not (batch / open_budget.DISPATCH).exists()

    approval = {**frozen_button.approval_template(batch), "approved_by": "offline fixture", "approval_ref": "test only"}
    approval_file = tmp_path / "test-only-approval.json"
    atomic_json(approval_file, approval)
    frozen_button.authorize(batch, approval_file)
    observed = frozen.execute(loaded, batch, request_id=request.slot)
    assert frozen.execute(loaded, batch, request_id=request.slot) == observed
    assert calls == [(request, batch / "physical" / request.slot)]
    assert open_budget.inspect(batch)["native_run_ids_unique"] == 0


def test_existing_invocation_reopens_without_dispatch(tmp_path, monkeypatch):
    def must_not_dispatch(*args, **kwargs):
        pytest.fail("An existing slot must be resolved before dispatch")

    loaded = _loaded(tmp_path)
    monkeypatch.setattr(frozen, "_snapshot_call", must_not_dispatch)
    request = frozen.host_request(loaded)
    case = tmp_path / request.slot
    atomic_json(case / "request.json", asdict(request))
    (case / "program.py").write_text(loaded.source, encoding="utf-8")
    assert frozen.read_result(loaded, tmp_path)["state"] == "awaiting_receipt"
    with pytest.raises(frozen.CapabilityError, match="awaiting its existing receipt"):
        frozen.execute(loaded, tmp_path)

    receipt = {**asdict(request), "worker_module": loaded.capability.worker, "status": "worker_error"}
    atomic_json(case / "receipt.json", receipt)
    assert frozen.execute(loaded, tmp_path) == receipt
    (case / "program.py").write_text("result = {'other': True}\n", encoding="utf-8")
    with pytest.raises(frozen.CapabilityError, match="Program bytes differ"):
        frozen.read_result(loaded, tmp_path)


def test_batch_consumer_checks_new_reservation_before_dispatch(tmp_path, monkeypatch):
    loaded = _loaded(tmp_path)
    output = tmp_path / "physical" / "v6_known"
    monkeypatch.setattr(frozen, "_snapshot_call", lambda *a, **kw: pytest.fail("unexpected launch"))
    atomic_json(tmp_path / open_budget.CONFIG, {})
    with pytest.raises(frozen.CapabilityError, match="reservation"):
        frozen.execute(loaded, output)
    atomic_json(tmp_path / open_budget.CONFIG, {"test_only": True})
    with pytest.raises(frozen.CapabilityError, match="fixture batch"):
        frozen.execute(loaded, output)
    atomic_json(tmp_path / "budget.json", {"status": "closed"})
    with pytest.raises(ValueError, match="settled"):
        frozen.execute(loaded, output)
    assert not output.exists()


def test_report_rejects_incomplete_preregistration(tmp_path):
    atomic_json(tmp_path / frozen_delivery.REGISTRATION, {"denominator": 2, "slots": {"m2_known": {}}})
    with pytest.raises(ValueError, match="two planned slots"):
        frozen_delivery.native_report(tmp_path)


def test_v6_finalist_cannot_load_without_registered_selection(tmp_path, monkeypatch):
    item = frozen.lookup("slider-button", "open_press", "slider-spring-button-v6")
    task = SimpleNamespace(GOAL=item.goal, VERSION=item.api, WORKER_MODULE=item.worker,
                           TASK=SimpleNamespace(language=item.language))
    monkeypatch.setattr(m3_compare, "_load", lambda _: ({"blocks": {"B1": {}}}, task))
    monkeypatch.setattr(m3_compare, "_full_cases", lambda *args: [(ExperimentRequest("s0-r1"), "")])
    program = tmp_path / "program.py"
    program.write_text("result = {}")
    atomic_json(tmp_path / "blocks/B1/A/frozen/manifest.json", {
        "accepted_finalist": True, "version": item.version, "route": {},
        "selection_receipts": {"finalist": []},
    })
    with pytest.raises(frozen.CapabilityError, match="Incomplete independent selection"):
        frozen._v6_runtime(tmp_path, item, program)
