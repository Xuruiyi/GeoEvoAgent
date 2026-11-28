"""Retainer source partition and independent support regression tests."""

from copy import deepcopy

import pytest

from geoevo import retainer_p1 as p1
from geoevo.alignment_learning import EffectModel, alignment_frozen_decision
from geoevo.m3_supplement import read
from geoevo.retainer_direction_review import direction_requirements
from geoevo.retainer_directional_policy import (
    LEFT,
    LIFTED_CONTACT,
    PUBLIC_FEEDBACK,
    RIGHT,
    SEGMENTED_CONTACT,
    TRACKED_EGRESS_CONTACT,
    source_for,
)
from geoevo.retainer_effects import (
    FIXTURE_MARGINS,
    _design,
    compile_frozen,
    directional_frozen_decision,
)
from geoevo.retainer_source import SCHEMA, confirm_source, freeze_source, project_pairs


def _bundle(partition, seeds, *, kind="synthetic"):
    pairs, host = [], []
    for number, seed in enumerate(seeds):
        context = "high_y" if number % 2 else "low_y"
        effects = []
        for action in ("A", "B"):
            run = f"run-{seed}-{action}"
            metrics = {"opening_m": .093, "clearance_m": .155}
            effects.append({
                "status": "observed", "action": action, "context": context, "source_compliant": True,
                "public": metrics, "readiness": {"public": True, "public_open_held": True},
                "provenance": {"run_id": run, "layout_id": str(seed), "partition": partition,
                               "goal": "retainer_inspection", "evidence_class": kind,
                               "slot": f"slot-{seed}-{action}", "scoring_version": "test-score"},
                "cost_steps": 53 if action == "A" else 54,
            })
            host.append({"geometry": metrics.copy(), "run_id": run, "slot": f"slot-{seed}-{action}",
                         "score_version": "test-score", "source_compliant": True,
                         "native_open_held": True, "native_ready": True, "violations": []})
        pairs.append({"matched": True, "status": "observed", "first_different_command_step": 17, "effects": effects})
    return {"schema": SCHEMA, "evidence_class": kind, "pairs": pairs, "host_validation": host}


def _freeze(learning, selection):
    return freeze_source(learning, selection, margins=FIXTURE_MARGINS, evidence_class="synthetic")


def test_freeze_public_only_and_confirmation_does_not_refit():
    learning = _bundle("p1-learning", [1, 2, 3, 4])
    selection = _bundle("p1-selection", [5, 6])
    confirmation = _bundle("p1-confirmation", [7, 8])
    asset = _freeze(learning, selection)
    compiled = compile_frozen(asset)
    assert all("host_validation" not in source for source in asset["fit"].values() if source)
    assert all(row["enabled"] for row in asset["selection"])
    assert confirm_source(asset, confirmation)["eligible"]
    confirmation["host_validation"][0]["geometry"]["opening_m"] = .056
    assert not confirm_source(asset, confirmation)["eligible"]
    assert compile_frozen(asset) == compiled
    picked = alignment_frozen_decision(asset["table"], "low_y", asset["goal_requirements"][LEFT], True)
    assert picked["action"] == "A"
    assert picked["ranking"][0]["sources"] == ["run-1-A", "run-3-A"]


def test_direction_support_reaches_frozen_target_and_confirmation():
    learning, selection, confirmation = (_bundle(phase, layouts) for phase, layouts in (
        ("p1-learning", [1, 2, 3, 4]), ("p1-selection", [5, 6]), ("p1-confirmation", [7, 8]),
    ))
    for bundle in (learning, selection, confirmation):
        for pair in bundle["pairs"]:
            for effect in pair["effects"]:
                effect["direction_evidence"] = {
                    LEFT: {"nominal_centerline_clear": effect["action"] == "A"},
                    RIGHT: {"nominal_centerline_clear": effect["action"] == "B"},
                }
    asset = freeze_source(learning, selection, margins=FIXTURE_MARGINS, evidence_class="synthetic",
                          directional_requirements=direction_requirements())
    for goal, action in ((LEFT, "A"), (RIGHT, "B")):
        row = directional_frozen_decision(asset["table"], "low_y", asset["goal_requirements"], goal, True)
        assert row["action"] == action
    assert 'choice = directional_frozen_decision(retainer_table' in compile_frozen(asset)
    assert confirm_source(asset, confirmation)["eligible"]
    confirmation["pairs"][0]["effects"][0]["direction_evidence"][RIGHT]["nominal_centerline_clear"] = True
    assert not confirm_source(asset, confirmation)["eligible"]


def test_dec_uses_public_direction_support_to_rank_equal_scalar_pairs():
    model = EffectModel(_design(FIXTURE_MARGINS))
    offers = dict.fromkeys(("low_y", "high_y"), ("A", "B"))
    evidence = [("low_y", action, goal, (goal == LEFT) == (action == "A"))
                for _ in range(4) for goal in (LEFT, RIGHT) for action in ("A", "B")]
    assert p1._rank_pairs(model, "DEC", offers)[0].context == "low_y"
    assert p1._rank_pairs(model, "DEC", offers, evidence)[0].context == "high_y"
    assert p1._rank_pairs(model, "BAL", offers, evidence) == model.rank_pairs("BAL", offers)


def test_late_evidence_and_duplicate_layout_do_not_supply_support():
    learning = _bundle("p1-learning", [1, 2, 3, 4])
    selection = _bundle("p1-selection", [5, 6])
    for effect in learning["pairs"][2]["effects"]:
        effect.update(status="late", public={"opening_m": None, "clearance_m": None})
    learning["pairs"].append(deepcopy(learning["pairs"][0]))
    asset = _freeze(learning, selection)
    fallback = alignment_frozen_decision(asset["table"], "low_y", asset["goal_requirements"][LEFT], True)
    assert fallback == {"action": "C", "reason": "no_supported_action", "ranking": []}
    assert all(row["learning_layouts"] == ["1"] and not row["enabled"]
               for row in asset["selection"] if row["context"] == "low_y")
    learning["pairs"][-1]["effects"][0]["provenance"]["run_id"] = "other-run-same-layout"
    with pytest.raises(ValueError, match="layout/action"):
        _freeze(learning, selection)


def test_partition_and_native_identity_are_checked_before_selection():
    learning = _bundle("p1-learning", [1, 2, 3, 4])
    selection = _bundle("p1-selection", [5, 6])
    with pytest.raises(ValueError, match="partition"):
        _freeze(selection, learning)
    with pytest.raises(ValueError, match="independent layouts"):
        confirm_source(_freeze(learning, selection), _bundle("p1-confirmation", [5, 7]))
    selection["host_validation"][0]["score_version"] = "changed-scorer"
    with pytest.raises(ValueError, match="host evidence"):
        _freeze(learning, selection)
    row = {"assignment": {"partition": "target-qualification", "goal": "retainer_inspection"},
           "evidence_class": "native"}
    with pytest.raises(ValueError, match="licensed source"):
        project_pairs([row], margins=FIXTURE_MARGINS, resolution=FIXTURE_MARGINS)


@pytest.mark.parametrize("profile", (LIFTED_CONTACT, TRACKED_EGRESS_CONTACT))
def test_licensed_controller_reaches_sampling_and_frozen_deployment(tmp_path, profile):
    profiles = {"c_profile": PUBLIC_FEEDBACK, "control_profile": profile}
    learning = {**_bundle("p1-learning", [1, 2, 3, 4]), "control_profiles": profiles}
    selection = {**_bundle("p1-selection", [5, 6]), "control_profiles": profiles}
    asset = _freeze(learning, selection)
    assert {key: asset[key] for key in profiles} == profiles
    p1.prepare(p1.FIXTURE_PLAN, tmp_path, fixture=True)
    config = p1._load(tmp_path)
    config["source_admission"]["definitions"] = profiles
    jobs = p1._source_jobs(config, "b1", "initialize", {"low_y": [21, "retained"]})
    assert [program for _, program in jobs] == [source_for(role, **profiles) for role in ("A", "B")]
    assert p1._deployed(config) == source_for("C", **profiles)
    deployed = p1._deployed(config, asset)
    for program in [*(program for _, program in jobs), p1._deployed(config), deployed]:
        assert f"control_profile = {profile!r}" in program
        assert "def directional_push(" in program
    assert "def fresh_opening(" in deployed
    assert "def select_retainer_opening(" in deployed
    assert 'reading = fresh_opening(report, "frozen_entry")' in deployed
    source_rows = p1._run_slots(tmp_path, p1._directory(tmp_path, "b1", "initialize"), config, "b1:initialize", jobs)
    targets = p1._targets(config, "b1", [(22, "returning")], {"DEC": asset})
    target_rows = p1._run_slots(
        tmp_path, p1._directory(tmp_path, "b1", "target"), config, "b1:target", targets[:1],
    )
    assert len(source_rows + target_rows) == 3
    assert all(row["verified"] and row["control_profile"] == profile for row in source_rows + target_rows)
    assert target_rows[0]["public_opening_choice"]["frozen_selection"]["context"] == "low_y"
    wrong = {**selection, "control_profiles": {"c_profile": PUBLIC_FEEDBACK}}
    with pytest.raises(ValueError, match="same controller"):
        _freeze(learning, wrong)


def test_native_plan_distinguishes_licensed_source_histories_before_dispatch(tmp_path, monkeypatch):
    plan = read(p1.BATCH4_PLAN)
    allocations, layouts = p1._allocation(plan, fixture=False)
    assert sum(allocations.values()) == 258
    assert len(layouts) == 126
    bundle = _bundle("source-development", [1, 2, 3, 4])
    for host in bundle["host_validation"]:
        seed = int(host["run_id"].split("-")[1])
        host["condition"] = "retained" if seed % 2 else "returning"
    review = p1._sampling_check(plan, [bundle], FIXTURE_MARGINS)
    assert review["status"] == "insufficient_discrimination"
    assert review["licensed_pairs"] == {"low_y": 2, "high_y": 2}
    effects = [
        ((.079, .124, 48), (.092, .135, 230)),
        ((.092, .124, 48), (.079, .139, 60)),
        ((.082, .156, 230), (.070, .176, 230)),
        ((.081, .169, 230), (.092, .156, 120)),
    ]
    for pair, values in zip(bundle["pairs"], effects, strict=True):
        for effect, (opening, clearance, steps) in zip(pair["effects"], values, strict=True):
            effect.update(public={"opening_m": opening, "clearance_m": clearance}, cost_steps=steps)
    review = p1._sampling_check(plan, [bundle], FIXTURE_MARGINS)
    assert review["status"] == "passed"
    assert all(review["matched_history_choice_differences"].values())
    assert not review["counts_toward_p1_learning"]
    assert review["sampling_high_minimums_m"] == {"opening_m": .075, "clearance_m": .152}
    # Inject a licensed host response to exercise preparation and approval
    # terms without registering authority, starting a worker or changing the archive.
    decision = {"qualification_id": "fixture-qualified", "p1_admitted": True,
                "definitions": {"control_profile": SEGMENTED_CONTACT, "c_profile": PUBLIC_FEEDBACK},
                "margins_m": FIXTURE_MARGINS}
    host = {"project_remaining": {"physical_launches": 3658}, "excluded_layouts": [1, 2],
            "qualification_archive": "fixture-qualified", "backend_environment": {"MUJOCO_GL": "osmesa"},
            "workers": 4}
    monkeypatch.setattr(p1, "_qualification", lambda _: (decision, host, [bundle]))
    prepared = p1.prepare(p1.BATCH4_PLAN, tmp_path, admission=tmp_path / "fixture-admission.json")
    assert prepared["registered"] == 258 and not prepared["physical_authority"]
    config = p1._load(tmp_path)
    approval = {**p1._approval(tmp_path, config), "approved_by": "fixture", "approval_ref": "fixture"}
    assert p1._matches_approval(tmp_path, config, approval)
    assert not p1._matches_approval(tmp_path, config, {**approval, "source_definitions": {}})
    assert not (tmp_path / "authorization.json").exists()
    assert set(p1._learning_menu(bundle, 1)) == {"low_y", "high_y"}
    bundle["pairs"] = bundle["pairs"][:-1]
    assert set(p1._learning_menu(bundle, 1)) == {"high_y"}


def test_registered_replacement_executes_from_matched_entry(tmp_path):
    selection = _bundle("p1-selection", [5, 6])
    learning = _bundle("p1-learning", [1, 2, 3, 4])

    def freeze_without(action):
        public = deepcopy(learning)
        for pair in public["pairs"]:
            for effect in pair["effects"]:
                if effect["context"] == "high_y" and effect["action"] == action:
                    effect.update(status="late", public={"opening_m": None, "clearance_m": None})
        return _freeze(public, selection)

    dec, ent = freeze_without("A"), freeze_without("B")
    review = p1._deployment_check(dict.fromkeys(p1.ARMS, ent) | {"DEC": dec})
    assert review["status"] == "passed"
    assert ["high_y", LEFT] in review["DEC_ENT_legal_candidate_substitution"]
    assert p1._deployment_check(dict.fromkeys(p1.ARMS, dec))["status"] == "selection_converged"
    p1.prepare(p1.FIXTURE_PLAN, tmp_path, fixture=True)
    config = p1._load(tmp_path)
    panel = [(76099, "returning")]
    block = "b1"
    assets = {"DEC": dec, "ENT": ent}
    target_rows = p1._run_slots(
        tmp_path, p1._directory(tmp_path, block, "target"), config, f"{block}:target",
        p1._targets(config, block, panel, assets),
    )
    jobs = p1._replacement_jobs(tmp_path, config, block, panel, assets)
    assert len(jobs) == 2
    replacement_rows = p1._run_slots(
        tmp_path, p1._directory(tmp_path, block, "replacement"), config, f"{block}:replacement", jobs,
    )
    results = p1._replacement_summary(tmp_path, block, target_rows + replacement_rows)
    left = next(row for row in results if row["goal"] == LEFT)
    assert left["pair"]["matched"]
    assert left["pair"]["actions"]["first_different_command_step"] == 17
    assert left["actual_replacement"]["action"] == "A"
    assert left["causal_gain"] and left["compliance_delta"] == -1
