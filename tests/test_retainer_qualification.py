"""Offline stage authorization, original receipt recovery and settlement."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from geoevo import experiments
from geoevo import retainer_qualification as qualification
from geoevo.m3_supplement import read
from geoevo.retainer_qualification_report import paired_panel


def test_zero_draft_and_unready_fixture_refuse_dispatch(tmp_path):
    old = tmp_path / "old"
    from geoevo.retainer_directional_study import prepare

    prepare(qualification.DEFAULT_CONFIG, old)
    with pytest.raises(ValueError, match="independently registered"):
        qualification.read_frozen(old, ["run", qualification.DEVELOPMENT])
    draft = tmp_path / "draft"
    qualification.prepare(qualification.DEFAULT_CONFIG, draft)
    with pytest.raises(ValueError, match="independent registration with matching approval"):
        qualification.dispatch(draft, qualification.DEVELOPMENT)
    assert qualification.report(draft)["registration_status"] == "draft"
    assert qualification.report(draft)["not_started"] == 40

    fixture = tmp_path / "fixture"
    qualification.prepare(qualification.DEFAULT_CONFIG, fixture, fixture=True)
    for stage in (qualification.SOURCE, qualification.TARGET):
        with pytest.raises(ValueError, match="passed frozen decision"):
            qualification.dispatch(fixture, stage, fixture=True)
    with pytest.raises(ValueError, match="original terminal receipts"):
        qualification.freeze_development(fixture)
    assert qualification.report(fixture)["ready_stage"] == qualification.DEVELOPMENT


def test_formal_dispatch_binds_independent_approval_and_uses_native_worker(tmp_path, monkeypatch):
    config = {**read(qualification.DEFAULT_CONFIG), "stage_criteria": qualification.DEFAULT_GATES}
    path = tmp_path / "planned.json"
    path.write_text(json.dumps(config))
    archive = tmp_path / "staged"
    qualification.prepare(path, archive, registration_id="qualification-admin-test")
    registered = read(archive / "registration.json")
    terms = qualification._approval_binding(archive, registered)
    approval = tmp_path / "approval.json"
    authorized = {**terms, "approved_by": "synthetic-operator", "approval_ref": "synthetic-admin-test"}
    approval.write_text(json.dumps({**authorized, "layouts": {}}))
    with pytest.raises(ValueError, match="matching approval"):
        qualification.authorize(archive, approval)
    approval.write_text(json.dumps(authorized))
    assert qualification.read_frozen(archive, ["authorize", str(approval)])["authority"] == 40

    handoff = []

    def stop_before_workers(items, directory, workers, *, worker_module):
        handoff.extend((request, worker_module, directory, workers) for request, _ in items)
        raise RuntimeError("fixture intercepted native startup")

    monkeypatch.setattr(experiments, "collect_pairs", stop_before_workers)
    with pytest.raises(ValueError, match="passed frozen decision"):
        qualification.dispatch(archive, qualification.SOURCE)
    with pytest.raises(RuntimeError, match="fixture intercepted"):
        qualification.dispatch(archive, qualification.DEVELOPMENT)
    assert len(handoff) == 8
    assert all((request.partition, worker, directory, workers) == (
        qualification.DEVELOPMENT, qualification.WORKER_MODULE, archive / qualification.DEVELOPMENT, 1,
    ) for request, worker, directory, workers in handoff)
    report = qualification.report(archive)
    assert report["unresolved"] == 8 and report["not_started"] == 32
    assert report["real_usage"]["physical_launches"] == 0
    with pytest.raises(ValueError, match="Resolve original attempts"):
        qualification.settle(archive, close=True, reason="synthetic admin test")


def test_development_recovers_receipt_without_relaunch_and_freezes_threshold(tmp_path, monkeypatch):
    qualification.prepare(qualification.DEFAULT_CONFIG, tmp_path, fixture=True)
    original = qualification.dispatch(tmp_path, qualification.DEVELOPMENT, fixture=True)
    assert original["states"] == {"compliant": 8}
    decision = qualification.freeze_development(tmp_path)
    assert decision["status"] == "passed"
    before = original["rows"][0]
    receipt = tmp_path / qualification.DEVELOPMENT / before["slot"] / "receipt.json"
    receipt.unlink()

    def unexpected_launch(*args, **kwargs):
        pytest.fail("original receipt recovery must not launch a worker")

    monkeypatch.setattr(experiments, "collect_pairs", unexpected_launch)
    assert qualification.report(tmp_path, qualification.DEVELOPMENT)["states"]["unresolved"] == 1
    recovered = qualification.dispatch(tmp_path, qualification.DEVELOPMENT, fixture=True)
    assert read(receipt)["recovered_from_native_terminal"]
    assert recovered["rows"][0]["run_id"] == before["run_id"]
    assert qualification.freeze_development(tmp_path) == decision
    closed = qualification.settle(tmp_path, close=True, reason="offline interruption test")
    assert closed["status"] == "closed" and closed["not_started"] == 32 and closed["unresolved"] == 0


def test_frozen_batch2_decisions_match_cli_and_both_path_spellings(tmp_path):
    archive = Path("outputs/v3-batch2/qualification-fixture")
    relative = qualification.report(archive)
    absolute = qualification.report(archive.resolve())
    cli = qualification.read_frozen(archive, ["report"])
    assert relative["native_runs"] == absolute["native_runs"] == cli["native_runs"] == 40
    expected = {name: read(archive / name / "decision.json") for name in qualification.SLOTS}
    assert relative["decisions"] == absolute["decisions"] == cli["decisions"] == expected

    altered = tmp_path / "altered"
    shutil.copytree(archive, altered)
    # The historical archive recorded absolute paths. Rebase the test copy first
    # so the only later difference is the command in the actual native trace.
    for stage in qualification.SLOTS:
        path = altered / stage / "decision.json"
        path.write_text(path.read_text().replace(str(archive.resolve()), str(altered)))
    reproduced = qualification.report(altered, qualification.SOURCE)
    witness = next(row for row in reproduced["rows"] if row["condition"] == "returning" and row["planned_u"] == "A")
    trace = Path(witness["trace"])
    lines = trace.read_text().splitlines(keepends=True)
    command = json.loads(lines[0])
    command["action"]["arms"]["primary"]["target"]["$array_inline"][0] += .01
    lines[0] = json.dumps(command) + "\n"
    trace.write_text("".join(lines))
    with pytest.raises(ValueError, match="Frozen stage decision differs from the original evidence: source-qualification"):
        qualification.report(altered, qualification.SOURCE)


def test_paired_report_keeps_missing_denominator_and_charges_shared_run_once():
    known = {
        "verified": True, "state": "verified", "success": True, "constraint": False,
        "run_id": "run-shared", "receipt": "fixture/receipt.json", "steps": 5,
    }
    failed = {"verified": False, "state": "terminal_failure", "success": False, "constraint": True,
              "run_id": "run-failed", "receipt": "timeout/receipt.json", "steps": 4}
    plan = [{"cell": ["regression", cell], "role": arm, "slot": slot} for cell, arm, slot in (
        (1, "candidate", "shared"), (1, "parent", "shared"), (2, "candidate", "not-started"),
        (2, "parent", "timeout"), (3, "candidate", "unknown"), (3, "parent", "absent"),
    )]
    comparison = paired_panel(plan, {
        "shared": known, "timeout": failed, "unknown": {"verified": False, "state": "unresolved"},
    }, roles=("candidate", "parent"))
    assert comparison["registered_slots"] == 6
    assert comparison["states"] == {"compliant": 2, "valid_failure": 1, "not_started": 2, "unresolved": 1}
    assert comparison["unique_cost"]["steps"] == 9
    assert comparison["comparisons"]["candidate_vs_parent"]["shared_run"] == 1
    assert comparison["comparisons"]["candidate_vs_parent"]["net_compliance_bounds"] == [-1, 2]
