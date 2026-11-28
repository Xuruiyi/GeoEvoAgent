"""Freeze the source-only projection of one closed native P1 block for D1."""

from pathlib import Path

from geoevo import d0_study, frozen_capability, open_budget, retainer_p1, retainer_source
from geoevo.m3_supplement import read
from geoevo.retainer_directional_policy import DIRECTIONS, INSPECTION, VERSION

CONTRACT = "retainer-d1-confirmed-p1-source-v1"
ARMS = {"balanced": "BAL", "dec": "DEC"}
EFFECT_FIELDS = ("public", "window", "readiness", "status", "direction_evidence")


def _project(registration, rows, jobs):
    requested = {request.slot: request.to_dict() for request, _ in jobs}
    actual = {row["assignment"]["slot"]: row["assignment"] for row in rows}
    if (actual != requested or len(actual) != len(rows) or not retainer_p1._settled(rows)
            or any(not row.get("run_id") for row in rows)):
        raise ValueError("D1 source assignments differ from the settled P1 source slots")
    return retainer_p1._project(registration, rows)


def _shared(archive, registration, rows, block, plan, phase):
    selected = [row for row in rows if row["source_phase"] == phase]
    jobs = retainer_p1._source_jobs(registration, block, phase, plan[phase])
    bundle = _project(registration, selected, jobs)
    if retainer_source.read_bundle(archive / "blocks" / block / phase) != _serialized(bundle):
        raise ValueError(f"Archived P1 {phase} does not match the licensed source receipts")
    return bundle


def _serialized(bundle):
    return {**retainer_source._public_bundle(bundle),
            **{key: bundle[key] for key in ("host_validation", "cost_by_native_run")}}


def _arm(archive, registration, rows, block, plan, arm, initial, selection, confirmation):
    root = archive / "blocks" / block / "arms" / arm
    learning = initial
    for number, panel in enumerate(plan["learning"][arm], start=1):
        directory = retainer_p1._directory(archive, block, "learning", arm, number)
        choice = read(directory / "choice.json")
        selected = choice.get("selected_context")
        if (selected not in panel or choice.get("selected_layout") != panel[selected][0]
                or (choice.get("block"), choice.get("arm"), choice.get("round")) != (block, arm, number)):
            raise ValueError("D1 source learning choice differs from the registered P1 round")
        jobs = retainer_p1._source_jobs(registration, block, "learning", {selected: panel[selected]},
                                       arm=arm, label=f"r{number}")
        phase = [row for row in rows if row["source_phase"] == "learning" and row["arm"] == arm
                 and row.get("receipt") and Path(row["receipt"]).parent.parent == directory]
        learning = retainer_p1._merge(learning, _project(registration, phase, jobs))
    if retainer_source.read_bundle(root / "learning") != _serialized(learning):
        raise ValueError(f"Archived P1 {arm} learning differs from the licensed source receipts")
    admission = registration["source_admission"]
    settings = registration["plan"]
    selector = retainer_source.freeze_source(
        learning, selection, margins=admission["margins_m"], evidence_class="native",
        high_minimums=settings.get("sampling_high_minimums_m"),
        directional_requirements=settings.get("direction_review", {}).get("requirements"),
        **retainer_source.control_options(admission["definitions"]),
    )
    if selector != read(root / "selector.json"):
        raise ValueError(f"Frozen D1 {arm} selector differs from the original P1 source fit")
    checked = retainer_source.confirm_source(selector, confirmation)
    if checked != read(root / "confirmation.json") or not checked["eligible"] or not checked["supported_rows"]:
        raise ValueError(f"D1 requires independent confirmation of supported P1 {arm} rows")
    return selector, retainer_p1._merge(learning, selection)


def _projection(selector, bundle, name):
    asset = {key: selector[key] for key in ("version", "encoding", "fallback")}
    table = selector["table"]
    if "direction_requirements" in table:
        asset["direction_requirements"] = table["direction_requirements"]
    asset["rows"] = []
    for item in selector["selection"]:
        if item["enabled"]:
            context, action = item["context"], item["action"]
            row = table["rows"][context][action]
            asset["rows"].append({
                "context": context, "action": action, "selection_run_id": item["selection_run_id"],
                "posterior": row["posterior"], "evidence": row["evidence"],
                **({"directions": row["directions"]} if "directions" in row else {}),
            })
    public = retainer_source._public_bundle(bundle)
    rows = [
        {"run_id": effect["provenance"]["run_id"], "source_workorder": INSPECTION, "source_license": name,
         "partition": effect["provenance"]["partition"], "layout": int(effect["provenance"]["layout_id"]),
         "candidate": effect["action"], "success": effect["source_compliant"],
         "public_effect": {key: effect[key] for key in EFFECT_FIELDS if key in effect}}
        for pair in public["pairs"] if pair["matched"] for effect in pair["effects"]
    ]
    return rows, asset, public


def collect(archive, block):
    """Reproduce P1's fit and independent confirmation without applying the D0 gain gate."""
    archive = archive.resolve()
    registration, close, terminal = d0_study.closed_p1(archive, require_d0=False)
    balance = open_budget.closed_project_balance(close)
    approval = read(archive / "authorization.json")
    if (not retainer_p1._matches_approval(archive, registration, approval) or terminal["inflight"]):
        raise ValueError("D1 requires the original closed and authorized P1 source")
    if block not in registration["plan"]["blocks"]:
        raise ValueError("Select a registered native P1 source block")
    block_report = terminal["blocks"][block]["confirmation"]
    if any(not block_report.get(arm, {}).get("eligible") for arm in ARMS.values()):
        raise ValueError("D1 requires independent confirmation for both frozen source contexts")
    plan = registration["plan"]["blocks"][block]
    source_rows = [row for row in terminal["rows"] if row["block"] == block
                   and row["source_phase"] in ("initialize", "learning", "selection", "confirmation")]
    initial, selection, confirmation = (
        _shared(archive, registration, source_rows, block, plan, phase)
        for phase in ("initialize", "selection", "confirmation")
    )
    projections = {
        name: _projection(*_arm(archive, registration, source_rows, block, plan, arm,
                                initial, selection, confirmation), name)
        for name, arm in ARMS.items()
    }
    _, p1_layouts = retainer_p1._allocation(registration["plan"], fixture=False)
    definitions = registration["source_admission"]["definitions"]
    origin = {
        "contract": CONTRACT, "p1_archive": str(archive), "registration_id": terminal["registration_id"],
        "block": block, "closed_balance": balance, "scoring_version": definitions["scoring_version"],
        "control": retainer_source.control_options(definitions),
        "retainer_side_view": definitions.get("retainer_side_view") is True,
        "excluded_layouts": sorted(p1_layouts),
    }
    return projections, origin


def historical_programs(version_root):
    """Use the original retained catalogue for the program-library treatment."""
    versions = {"version_root": Path(version_root)}
    return {
        f"retained/{goal}": frozen_capability.load(
            frozen_capability.lookup("retainer", goal, VERSION, condition="retained", **versions), **versions,
        ).source
        for goal in DIRECTIONS
    }


def contexts(projections=None, programs=None):
    roles = {
        role: {"version": f"d1-{role}-v1", "evidence_class": "native", "rows": []}
        for role in ("no-persistent-experience", "balanced-effects", "dec-effects", "strong-program-library")
    }
    if projections:
        for name in ARMS:
            rows, asset, _ = projections[name]
            roles[f"{name}-effects"].update(rows=rows, effect_asset=asset)
        roles["strong-program-library"].update(rows=projections["balanced"][0], programs=programs)
    return roles


def validate(spec):
    """Check the normal worker's input against its authorized source and historical programs."""
    origin = spec.get("source_origin")
    if origin is None:
        if spec["contexts"] != contexts() or spec.get("source_licenses"):
            raise ValueError("D1 context input needs a licensed, independently confirmed P1 source block")
        return {}
    projections, expected = collect(Path(origin["p1_archive"]), origin["block"])
    if origin != expected:
        raise ValueError("D1 source provenance, control and public readout differ from the original P1 block")
    licenses = spec["source_licenses"]
    if set(licenses) != ARMS.keys() or any(read(Path(licenses[name])) != public
                                          for name, (_, _, public) in projections.items()):
        raise ValueError("D1 source license differs from the authorized public projection")
    programs = historical_programs(spec["parent_library"]["version_root"])
    program_root = Path(spec["reference_plan"]["program_root"])
    if any(path.read_text(encoding="utf-8") in programs.values() for path in program_root.glob("*.py")):
        raise ValueError("A target reference cannot enter the historical program-library treatment")
    if spec["contexts"] != contexts(projections, programs):
        raise ValueError("D1 context differs from the licensed source or historical program projection")
    return expected
