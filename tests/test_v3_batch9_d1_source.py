"""Exercise the batch-nine source gate with archived offline P1 fixture data."""

from copy import deepcopy
from pathlib import Path

import pytest

from geoevo import (
    d0_study,
    first_program_worker,
    retainer_d1_source,
    retainer_p1,
    retainer_source,
    v3_batch9_downstream,
)
from geoevo.alignment_study import freeze_json
from geoevo.m3_supplement import read
from geoevo.retainer_directional import public_workorder
from geoevo.retainer_directional_policy import RIGHT, SCORING_VERSION

BATCH3 = Path("outputs/v3-batch3")
BATCH8 = Path("outputs/v3-batch8")
PARENT = BATCH8 / "returning-promotion-right/budget.json"


@pytest.fixture
def closed_source(tmp_path, monkeypatch):
    """Use real projection and confirmation with the archive readback supplied by a fixture."""
    original = BATCH3 / "p1-fixture"
    archive = tmp_path / "fixture-p1"
    registration = read(original / "registration.json")
    registration.update(evidence_class="native", pre_dispatch_review={"status": "passed"},
                        backend_environment={}, workers=1)
    registration["admission_host"]["qualification_archive"] = "fixture-qualification"
    admission = registration["source_admission"]
    admission.update(p1_admitted=True, qualification_id="fixture-qualification")
    admission["definitions"].update(scoring_version=SCORING_VERSION, retainer_side_view=True)
    terminal = read(BATCH3 / "retainer-p1-fixture-run.json")
    terminal.update(evidence_class="native", d0_admitted=False, inflight=0)
    terminal["rows"] = [row for row in terminal["rows"] if row["block"] == "b1"
                        and row["source_phase"] in ("initialize", "learning", "selection", "confirmation")]
    for row in terminal["rows"]:
        original_receipt = Path(row["receipt"])
        row.update(evidence_class="native",
                   receipt=str(archive / original_receipt.relative_to(original.resolve())))
        row["assignment"]["sampling"]["retainer_side_view"] = True

    block_path = archive / "blocks/b1"
    shared = {}
    for phase in ("initialize", "selection", "confirmation"):
        phase_rows = [row for row in terminal["rows"] if row["source_phase"] == phase]
        shared[phase] = retainer_p1._project(registration, phase_rows)
        retainer_source.save_bundle(block_path / phase, shared[phase])
    for arm in retainer_d1_source.ARMS.values():
        path = retainer_p1._directory(archive, "b1", "learning", arm, 1)
        freeze_json(path / "choice.json", read(retainer_p1._directory(original, "b1", "learning", arm, 1) / "choice.json"))
        learning = retainer_p1._merge(shared["initialize"], retainer_p1._project(
            registration, [row for row in terminal["rows"] if row["source_phase"] == "learning" and row["arm"] == arm],
        ))
        arm_path = block_path / "arms" / arm
        retainer_source.save_bundle(arm_path / "learning", learning)
        selector = retainer_source.freeze_source(
            learning, shared["selection"], margins=admission["margins_m"], evidence_class="native")
        freeze_json(arm_path / "selector.json", selector)
        confirmed = retainer_source.confirm_source(selector, shared["confirmation"])
        assert confirmed["eligible"]
        freeze_json(arm_path / "confirmation.json", confirmed)
        terminal["blocks"]["b1"]["confirmation"][arm] = confirmed

    freeze_json(archive / "registration.json", registration)
    freeze_json(archive / "runtime.json", read(original / "runtime.json"))
    freeze_json(archive / "authorization.json", {
        **retainer_p1._approval(archive, registration), "approved_by": "fixture", "approval_ref": "fixture",
    })
    settlement = {key: terminal[key] for key in ("registration_id", "evidence_class", "registered", "states",
                                                  "real_usage", "d0_admitted")}
    freeze_json(archive / "budget.json", dict(settlement, status="closed", inflight=0, unresolved=0,
                                              outstanding_reservation=0, project_remaining={"physical_launches": 10}))
    monkeypatch.setattr(retainer_p1, "_snapshot", lambda _archive, _arguments: terminal)
    allocate = retainer_p1._allocation
    monkeypatch.setattr(retainer_p1, "_allocation", lambda plan, *, fixture: allocate(plan, fixture=True))
    return archive


def test_batch9_d1_accepts_original_host_references_and_holds_unavailable_source(tmp_path):
    root = tmp_path / "preflight"
    terms = v3_batch9_downstream.prepare(root, PARENT, BATCH8 / "layout-exclusions.json", tmp_path / "absent")
    result = read(root / "preflight.json")
    d1 = result["d1"]["preflight"]
    assert d1["source_gate"]["state"] == "missing_closed_confirmed_native_p1"
    assert not d1["eligible"] and not (root / "d1/registration.json").exists()
    assert len(d1["requests"]) == 8
    for row in d1["requests"].values():
        assert not row["parent_has_complete_route"] and row["public_primitives_sufficient"]
        assert {item["layout"] for item in row["independent_references"]} == {66501, 66502}
        assert all(item["public_primitives"] for item in row["independent_references"])
        assert row["current_delivery"]["scope_version"] == "retainer-directional-v1-left-returning-segmented-v15-C"
    assert terms["d0"]["stage_slots"] == {"same-data": 414, "same-budget": 894}

    spec = read(root / "d1-spec.json")
    bad = deepcopy(spec)
    bad["contexts"]["dec-effects"]["rows"].append({"run_id": "foreign"})
    with pytest.raises(ValueError, match="independently confirmed P1"):
        first_program_worker.preflight(bad)
    bad = deepcopy(spec)
    for request in bad["requests"]:
        request["sampling"].pop("retainer_side_view")
    with pytest.raises(ValueError, match="same work order and condition"):
        first_program_worker.preflight(bad)
    bad = deepcopy(spec)
    for request in bad["requests"]:
        request.update(goal=RIGHT, workorder=public_workorder(RIGHT))
    with pytest.raises(ValueError, match="same work order and condition"):
        first_program_worker.preflight(bad)


def test_batch9_d1_freezes_four_contexts_without_formal_d0_gain(tmp_path, closed_source):
    root = tmp_path / "preflight"
    terms = v3_batch9_downstream.prepare(
        root, PARENT, BATCH8 / "layout-exclusions.json", closed_source, source_block="b1",
    )
    spec = read(root / "d1-spec.json")
    d1 = read(root / "preflight.json")["d1"]["preflight"]
    assert terms["d1"]["source_gate"]["state"] == "confirmed"
    assert terms["d0"]["gaps"][0] == "closed_native_p1_meeting_d0_thresholds"
    with pytest.raises(ValueError, match="Formal D0"):
        d0_study.closed_p1(closed_source)
    assert d1["qualified_source_contexts_available"]
    assert set(spec["contexts"]) == set(first_program_worker.CONTEXT_ROLES)
    assert spec["contexts"]["no-persistent-experience"]["rows"] == []
    programs = spec["contexts"]["strong-program-library"]["programs"]
    assert set(programs) == {"retained/retainer_pick_from_left", "retained/retainer_pick_from_right"}
    for path in (root / "reference-programs").glob("*.py"):
        assert path.read_text(encoding="utf-8") not in programs.values()

    bad = deepcopy(spec)
    bad["contexts"]["dec-effects"]["rows"][0]["partition"] = first_program_worker.REFERENCE
    with pytest.raises(ValueError, match="differs from the licensed source"):
        first_program_worker.preflight(bad)
    bad = deepcopy(spec)
    bad["contexts"]["dec-effects"]["rows"][0]["public_effect"]["private_score"] = 1.0
    with pytest.raises(ValueError, match="differs from the licensed source"):
        first_program_worker.preflight(bad)
    bad = deepcopy(spec)
    bad["source_origin"]["retainer_side_view"] = False
    with pytest.raises(ValueError, match="public readout differ"):
        first_program_worker.preflight(bad)
    license_path = Path(spec["source_licenses"]["dec"])
    projected = read(license_path)
    projected["pairs"][0]["effects"][0]["private_score"] = 1.0
    freeze_json(tmp_path / "mutated-license.json", projected)
    spec["source_licenses"]["dec"] = str(tmp_path / "mutated-license.json")
    with pytest.raises(ValueError, match="authorized public projection"):
        first_program_worker.preflight(spec)
