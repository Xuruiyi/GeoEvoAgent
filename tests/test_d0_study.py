"""D0 keeps formal assignments and fixture provider roles distinct."""

from geoevo import d0_study as d0
from geoevo import retainer_p1, retainer_qualification, retainer_source


def test_d0_unstarted_slots_keep_registered_denominator(tmp_path):
    root = tmp_path / "d0"
    config = d0.fixture_config()
    prepared = d0.prepare(root, config)
    assert prepared["physical_authority"] == 0
    report = d0.report(root)
    for stage in d0.STAGES:
        panel = report["stages"][stage]
        assert panel["registered_target_slots"] == 10
        assert panel["registered_execution_slots"] == prepared["stage_slots"][stage]
        assert panel["comparison"]["states"] == {"not_started": 10}
        assert len(panel["rows"]) == 10


def test_aspire_provider_exposes_whole_program_revisions():
    parent = d0.source_for("C", c_profile=d0.PUBLIC_FEEDBACK)
    public = {"learning": {"pairs": []}}
    proposals = d0.OfflineAspire().propose(public=public, parent=parent, count=d0.PROPOSALS)
    assert len(proposals) == len({row["source"] for row in proposals}) == 8
    assert proposals[0]["source"] == parent


def test_native_source_camera_reaches_the_qualification_p1_and_d0_worker_requests(tmp_path):
    qualification = {
        "evidence_class": "native", "layouts": {"source-development": [50105, 50106]},
        "partition_slots": {"source-development": 8}, "task_version": "retainer-directional-v1",
        "scoring_version": d0.SCORING_VERSION, "retainer_side_view": True,
    }
    assert all(row["sampling"] == {"retainer_side_view": True} for row in retainer_qualification._assignments(qualification))
    definitions = retainer_source.qualification_definitions(qualification)
    source = {"source_admission": {"definitions": definitions}}
    jobs = retainer_p1._source_jobs(source, "b1", "initialize", {"low_y": (50201, "retained")})
    assert all(request.sampling["retainer_side_view"] is True for request, _ in jobs)
    targets = retainer_p1._targets(source, "b1", [(50202, "retained")], {})
    assert all(request.sampling["retainer_side_view"] is True for request, _ in targets)
    p1 = tmp_path / "p1"
    d0.freeze_json(p1 / "registration.json", source)
    config = d0.formal_config(p1, tmp_path / "parent.json", {})
    layout = config["blocks"]["b1"]["same-data"]["targets"][0]
    job = d0._job(tmp_path, config, "same-data", "b1", "parent-program", "target", layout,
                 next(iter(d0.DIRECTIONS)), "C", d0.source_for("C"))
    assert job["request"]["sampling"] == {"retainer_side_view": True}


def test_aspire_revision_uses_matched_trials_and_reuses_their_original_slots(tmp_path, monkeypatch):
    config = {**d0.fixture_config(), "aspire_search_waves": list(d0.ASPIRE_SEARCH_WAVES)}
    stage, block = "same-data", "B1"
    verifiers = config["blocks"][block][stage]["aspire-verifiers"]
    launches = {}
    calls = []

    class Provider:
        def propose(self, *, public, parent, count, first=1, feedback=None):
            calls.append((parent, first, count, feedback))
            return [{"id": f"p{index}", "source": f"result = {{'candidate': {index}}}\n", "origin": f"original-{index}"}
                    for index in range(first, first + count)]

    def execute(root, cfg, selected_stage, jobs):
        outcomes = []
        for job in jobs:
            slot = job["request"]["slot"]
            if slot not in launches:
                pair = tmp_path / f"{slot}-pair.json"
                d0.freeze_json(pair, {"public_samples": {"after_u": {"step": 30}}, "host_evaluation": {"private": 1}})
                launches[slot] = {"assignment": job["request"], "registered_disposition": "compliant",
                                  "run_id": f"original-run-{slot}", "steps": 30 if slot == "p6" else 42,
                                  "verified": True, "pair": str(pair)}
            outcomes.append(launches[slot])
        return outcomes

    monkeypatch.setattr(d0, "_execute_jobs", execute)
    result = d0._aspire(tmp_path, config, stage, block, {"learning": {}}, [], verifiers, Provider())
    assert [(first, count) for _, first, count, _ in calls] == [(1, 4), (5, 4)]
    parent, _, _, feedback = calls[1]
    assert parent == "result = {'candidate': 1}\n"
    assert feedback["revision_parent_candidate"] == "p1"
    assert [row["run_id"] for row in feedback["trials"]] == [f"original-run-p{index}" for index in range(1, 5)]
    assert all(row["final_public_observation"] == {"step": 30} and "private" not in row for row in feedback["trials"])
    assert len(launches) == 9
    assert {row["assignment"]["seed"] for slot, row in launches.items() if slot != "independent"} == {verifiers[0]["seed"]}
    assert launches["independent"]["assignment"]["seed"] == verifiers[1]["seed"]
    assert result[1]["admitted"] == "p6"
    assert d0._aspire(tmp_path, config, stage, block, {"learning": {}}, [], verifiers, Provider()) == result
    assert len(calls) == 2 and len(launches) == 9
