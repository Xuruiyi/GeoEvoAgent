"""Register, dispatch and reconcile bounded open-learning actor slots."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from cap_harness.artifacts import atomic_json
from geoevo import actor_batch, m3_actor
from geoevo import open_actor_ledger as ledger
from geoevo import open_actor_provider as provider

DEFAULT_CONFIG = Path("configs/geoevo/open-actor.json")
LIVE_BLOCKER = (
    "The configured Codex CLI provides no enforced aggregate billed input, "
    "reasoning-inclusive output, or model entry and retry bounds through disconnect."
)
OFFLINE = "offline"
LIVE = "codex exec"
BOUNDED = provider.BOUNDED
FIXTURE = provider.FIXTURE
HARD_LIMITS = {"max_calls": 36, "max_model_input": 1_800_000, "max_model_output": 360_000}


def _config(root: Path) -> dict:
    config = m3_actor.read_json(root / "registration.json")["actor"]
    validate_config(config, slots=1)
    return config


def validate_config(config: dict, slots: int = 36) -> None:
    """Validate the budget and the selected backend's reservation contract."""
    integer_fields = (
        "max_calls",
        "max_model_input",
        "max_model_output",
        "max_input_bytes",
        "max_output_bytes",
        "timeout_s",
    )
    if config.get("backend") not in {LIVE, OFFLINE, BOUNDED, FIXTURE}:
        raise ValueError("Choose the configured live backend or the explicit offline backend")
    if any(type(config.get(key)) is not int or config[key] <= 0 for key in integer_fields):
        raise ValueError("Actor limits must be positive integers")
    hard_limits = ({field: ledger.D0_LIMITS[key] for key, field in ledger.LIMIT_FIELDS.items()}
                   if config.get("batch_allocation") == ledger.FORMAL_D0 and config["backend"] == BOUNDED
                   else HARD_LIMITS)
    if any(config[key] > limit for key, limit in hard_limits.items()):
        raise ValueError("The actor registration exceeds the pilot hard limits")
    identity_fields = ("model", "reasoning_effort")
    if config["backend"] in {LIVE, OFFLINE}:
        identity_fields += ("cli_version",)
    if any(
        not isinstance(config.get(key), str) or not config[key].strip() for key in identity_fields
    ):
        raise ValueError("Actor model, reasoning effort and backend version must be registered")
    if not 0 < slots <= config["max_calls"]:
        raise ValueError("The design exceeds the actor entry budget")
    if config["backend"] in {BOUNDED, FIXTURE}:
        provider.validate(config)
        if any(
            value > ledger.limits(config)[key]
            for key, value in config["provider"]["bounds"].items()
        ):
            raise ValueError("One provider reservation exceeds the registered actor budget")
        if (config["backend"] == BOUNDED or "batch_ledger" in config) and (
            not isinstance(config.get("batch_ledger"), str)
            or not Path(config["batch_ledger"]).is_absolute()
            or config.get("batch_allocation") not in {*ledger.ALLOCATIONS, *ledger.INDEPENDENT_LIMITS}
        ):
            raise ValueError("The live actor needs a frozen batch ledger and allocation")
        if config.get("batch_allocation") == ledger.ROUTE_VALIDATION and any(
            config["provider"]["bounds"][key] > limit
            for key, limit in provider.VALIDATION_SUBMISSION_LIMITS.items()
        ):
            raise ValueError("The route validation exceeds its per-submission cap")
        return
    upper = config.get("offline_upper_bound")
    if not isinstance(upper, dict) or set(upper) != {"input", "output"}:
        raise ValueError("Offline accounting requires both input and output bounds")
    for field in ("input", "output"):
        if type(upper[field]) is not int or upper[field] <= 0:
            raise ValueError("Offline bounds must be positive integers")
        if config["max_calls"] * upper[field] > config[f"max_model_{field}"]:
            raise ValueError("Offline bounds must reserve capacity for every planned entry")


def register(root: Path, slot: str, prompt: str, *, block: str, arm: str, kind: str) -> Path:
    """Freeze a prompt and stage assignment as an actor slot becomes ready."""
    _config(root)
    if not slot or not slot.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Use a single actor slot ID")
    return m3_actor.register(root, slot, prompt, block=block, arm=arm, kind=kind)


def reserve_offline(root: Path, slot: str, submission: str) -> dict:
    """Exercise a submitted slot without a terminal receipt or real model entry."""
    _config(root)
    with m3_actor._lock(root):
        return m3_actor._reserve(root, m3_actor._slot(root, slot), OFFLINE, submission)


def _usage(usage: dict | None, config: dict, entered: bool, *, offline=True) -> dict | None:
    if usage is None:
        return None
    if not entered or not isinstance(usage, dict) or not {"input", "output"} <= usage.keys():
        raise ValueError("Usage must identify input and output for an entered call")
    if usage.keys() - {"input", "output", "reasoning_output", "cached_input"}:
        raise ValueError("Unknown usage field")
    if any(type(value) is not int or value < 0 for value in usage.values()):
        raise ValueError("Usage must consist of nonnegative integer counts")
    for channel, detail in (("input", "cached_input"), ("output", "reasoning_output")):
        if usage.get(detail, 0) > usage[channel]:
            raise ValueError("Usage detail exceeds its channel total")
        if offline and usage[channel] > config["offline_upper_bound"][channel]:
            raise ValueError("Usage exceeds the registered offline bound or the channel total")
    return usage


def record_offline(
    root: Path,
    slot: str,
    *,
    dispatch: str,
    source: str | None = None,
    usage: dict | None = None,
    error: str | None = None,
    entered: bool = True,
) -> dict:
    """Receive a synthetic terminal result, or resolve a matching synthetic submission."""
    config = _config(root)
    if config["backend"] != OFFLINE:
        raise ValueError("Offline receipts require the explicit offline backend")
    usage = _usage(usage, config, entered)
    if error is None and (not entered or not isinstance(source, str) or not source.strip()):
        raise ValueError(
            "A successful actor receipt requires a nonempty source from an entered call"
        )
    path = m3_actor._slot(root, slot)
    response = {"source": source} if source is not None else None
    if (
        response is not None
        and len((json.dumps(response, ensure_ascii=False, indent=2) + "\n").encode())
        > config["max_output_bytes"]
    ):
        error = error or "Actor response exceeds the application response byte limit"
    with m3_actor._lock(root):
        if (path / "receipt.json").exists():
            raise ValueError(f"Actor slot already received: {slot}")
        start_path = path / "dispatch.json"
        start = (
            m3_actor.read_json(start_path)
            if start_path.is_file()
            else m3_actor._reserve(root, path, OFFLINE, dispatch)
        )
        if start["backend"] != OFFLINE or start["submission"] != dispatch:
            raise ValueError("Terminal receipt does not match the reserved actor submission")
        m3_actor._bound_prompt(path, (path / "prompt.txt").read_bytes())
        if response is not None:
            raw = path / "response.json"
            if raw.is_file() and m3_actor.read_json(raw) != response:
                raise ValueError("Recovered response differs from the preserved raw response")
            if not raw.is_file():
                actor_batch._write(raw, response)
        receipt = {
            "slot": slot,
            "backend": OFFLINE,
            "offline": True,
            "dispatch": dispatch,
            "model": config["model"],
            "reasoning_effort": config["reasoning_effort"],
            "entered_calls": int(entered),
            "completed_calls": int(error is None),
            "status": "completed" if error is None else "failed",
            "started_at_utc": start["started_at_utc"],
            "ended_at_utc": datetime.now(timezone.utc).isoformat(),
            "usage": usage,
            "billable_upper": (
                config["offline_upper_bound"] if entered and usage is None else None
            ),
            "error": error,
            "raw_response": "response.json" if response is not None else None,
        }
        atomic_json(path / "receipt.json", receipt)
        return receipt


def source(path: Path) -> str | None:
    """Open the proposal only after binding its terminal evidence to this slot."""
    root = path.parent.parent
    path = m3_actor._slot(root, path.name)
    config = _config(root)
    if config["backend"] in {BOUNDED, FIXTURE}:
        return _provider_source(path, config)
    if config["backend"] != OFFLINE:
        raise ValueError(LIVE_BLOCKER)
    receipt_path = path / "receipt.json"
    if not receipt_path.is_file():
        raise ValueError(f"Actor slot has no terminal receipt: {path.name}")
    receipt = m3_actor.read_json(receipt_path)
    start = m3_actor.read_json(path / "dispatch.json")
    if (
        receipt["backend"] != config["backend"]
        or receipt["slot"] != path.name
        or receipt["dispatch"] != start["submission"]
        or receipt["model"] != config["model"]
        or receipt["reasoning_effort"] != config["reasoning_effort"]
        or receipt.get("offline") is not True
    ):
        raise ValueError("Actor receipt differs from the slot registration or submission")
    return m3_actor.source(path)


def status(root: Path) -> dict:
    """Distinguish untouched slots, unresolved submissions, and accounted results."""
    config = _config(root)
    with m3_actor._lock(root):
        state = m3_actor.status(root)
    if config["backend"] in {BOUNDED, FIXTURE}:
        return _provider_status(state, config)
    rows = state["slots"]
    offline = config["backend"] == OFFLINE
    if not offline and state["submitted_slots"]:
        raise ValueError("Unexpected live submission records require provider reconciliation")
    receipts = [row["receipt"] for row in rows if "receipt" in row]
    pending = [row["slot"] for row in rows if row["state"] == "submitted"]
    ready = [row["slot"] for row in rows if row["state"] == "ready"]
    future = config["max_calls"] - state["submitted_slots"]
    measured = {
        field: sum(row["usage"][field] for row in receipts if row["usage"] is not None)
        for field in ("input", "output")
    }
    terminal_unmetered = {
        field: sum((row["billable_upper"] or {}).get(field, 0) for row in receipts)
        for field in measured
    }
    exercise = None
    if offline:
        upper = config["offline_upper_bound"]
        inflight = {field: len(pending) * upper[field] for field in measured}
        remaining = {field: future * upper[field] for field in measured}
        exercise = {
            "entered_calls": state["entered_calls"],
            "completed_calls": state["completed_calls"],
            "metered_calls": state["metered_calls"],
            "measured": measured,
            "terminal_unmetered_upper": terminal_unmetered,
            "inflight_upper": inflight,
            "remaining_slots_upper": remaining,
            "total_upper": {
                field: measured[field]
                + terminal_unmetered[field]
                + inflight[field]
                + remaining[field]
                for field in measured
            },
        }
    return {
        **state,
        "entered_calls": 0,
        "completed_calls": 0,
        "metered_calls": 0,
        "real_submitted_slots": 0,
        "real_unresolved_slots": 0,
        "real_model_usage": {"input": 0, "output": 0},
        "unsubmitted_slots": ready,
        "unregistered_slots": config["max_calls"] - state["registered_slots"],
        "submitted_pending_slots": pending,
        "held_live_budget": {
            "calls": config["max_calls"],
            "input": config["max_model_input"],
            "output": config["max_model_output"],
        },
        "live_admission": "blocked",
        "live_blocker": LIVE_BLOCKER,
        "offline_exercise": exercise,
    }


def _provider_status(state: dict, config: dict) -> dict:
    rows = state["slots"]
    if any(row["actor"] != config for row in rows):
        raise ValueError("Provider actor configuration differs from a frozen slot")
    pending = [row["slot"] for row in rows if row["state"] == "submitted"]
    receipts = [row["receipt"] for row in rows if "receipt" in row]
    known = {
        "calls": state["entered_calls"],
        **{
            field: sum(row["usage"][field] for row in receipts if row["usage"] is not None)
            for field in ("input", "output")
        },
    }
    bounds = config["provider"]["bounds"]
    held = {key: len(pending) * bounds[key] for key in provider.CHANNELS}
    unmetered = {
        key: sum((row["billable_upper"] or {}).get(key, 0) for row in receipts)
        for key in provider.CHANNELS
    }
    exposure = {key: known[key] + held[key] + unmetered[key] for key in provider.CHANNELS}
    exercise = {
        "measured": known,
        "inflight_upper": held,
        "terminal_unmetered_upper": unmetered,
        "total_upper": exposure,
        "remaining_uncommitted": {
            key: value - exposure[key] for key, value in ledger.limits(config).items()
        },
        "bound_violations": [row["slot"] for row in receipts if row["bound_violations"]],
    }
    live = config["backend"] == BOUNDED
    return {
        **state,
        "entered_calls": state["entered_calls"] if live else 0,
        "completed_calls": state["completed_calls"] if live else 0,
        "metered_calls": state["metered_calls"] if live else 0,
        "live_admission": "requires_provider_check" if live else "offline_fixture",
        "real_submitted_slots": state["submitted_slots"] if live else 0,
        "real_unresolved_slots": len(pending) if live else 0,
        "real_terminal_unmetered_slots": sum(row["billable_upper"] is not None for row in receipts)
        if live
        else 0,
        "real_model_usage": {key: known[key] if live else 0 for key in ("input", "output")},
        "unsubmitted_slots": [row["slot"] for row in rows if row["state"] == "ready"],
        "unregistered_slots": config["max_calls"] - state["registered_slots"],
        "submitted_pending_slots": pending,
        "provider_accounting": exercise,
    }


def batch_status(path: Path, *, fixture: bool = False) -> dict:
    """Read registered journals within either real or explicitly synthetic accounting."""
    registration, journals = ledger.load(path)
    if (registration.get("test_only") is True) != fixture:
        raise ValueError("Use fixture accounting only with an explicitly synthetic batch")
    allocations = {}
    totals = {
        field: dict.fromkeys(provider.CHANNELS, 0)
        for field in (
            "measured",
            "inflight_upper",
            "terminal_unmetered_upper",
            "total_upper",
        )
    }
    for name, root in journals.items():
        limit = registration["allocations"][name]
        if not (root / "registration.json").is_file():
            allocations[name] = {"limit": limit, "state": "not_registered"}
            continue
        config = _config(root)
        ledger.bind(root, config)
        accounting = status(root)
        charges = accounting["provider_accounting"]
        for field, total in totals.items():
            for key in provider.CHANNELS:
                total[key] += charges[field][key]
        allocations[name] = {
            "limit": limit,
            "state": "registered",
            "journal": str(root),
            "submitted": accounting["submitted_slots"] if fixture else accounting["real_submitted_slots"],
            "unresolved": (len(accounting["submitted_pending_slots"])
                           if fixture else accounting["real_unresolved_slots"]),
            "terminal_unmetered": (
                sum(bool(row.get("receipt", {}).get("billable_upper")) for row in accounting["slots"])
                if fixture else accounting["real_terminal_unmetered_slots"]
            ),
            **charges,
        }
    return {
        "allocations": allocations,
        **totals,
        "limit": registration["limits"],
        "remaining_uncommitted": {
            key: registration["limits"][key] - totals["total_upper"][key] for key in provider.CHANNELS
        },
        "bound_violations": [
            f"{name}/{slot}"
            for name, row in allocations.items()
            for slot in row.get("bound_violations", [])
        ],
    }


def _bound_slot(path: Path, config: dict, start: dict) -> str:
    if (
        m3_actor.read_json(path / "slot.json")["actor"] != config
        or start["backend"] != config["backend"]
    ):
        raise ValueError("Provider dispatch differs from the registered actor slot")
    effective = (path / "prompt.txt").read_bytes()
    m3_actor._bound_prompt(path, effective)
    return effective.decode("utf-8")


def _verify_origin(result: dict, config: dict, start: dict, prompt: str) -> None:
    expected = {**provider.contract(config), "submission": start["submission"]}
    if result.get("state") == "terminal":
        expected["prompt"] = prompt
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "Provider receipt differs from the registered identity, bounds or effective prompt"
        )


def _record_provider(path: Path, config: dict, start: dict, result: dict) -> dict:
    prompt = _bound_slot(path, config, start)
    _verify_origin(result, config, start, prompt)
    if result.get("state") in {"pending", "not_found"}:
        return {
            "status": "submitted",
            "dispatch": start["submission"],
            "provider_state": result["state"],
        }
    if result.get("state") != "terminal":
        raise ValueError("Provider receipt must identify a terminal or unresolved submission")
    entries = result.get("entered_calls")
    if type(entries) is not int or entries < 0:
        raise ValueError(
            "Provider terminal must identify actual entries including automatic retries"
        )
    usage = _usage(result.get("usage"), config, bool(entries), offline=False)
    proposal = result.get("source")
    error = result.get("error")
    if error is not None and (not isinstance(error, str) or not error.strip()):
        raise ValueError("Provider terminal error must be a nonempty string")
    bounds = config["provider"]["bounds"]
    actual = {"calls": entries, **(usage or {})}
    violations = [key for key in provider.CHANNELS if actual.get(key, 0) > bounds[key]]
    response = {"source": proposal}
    if error is None:
        if not entries or not isinstance(proposal, str) or not proposal.strip():
            error = "Terminal result contains no usable source from a model entry"
        elif (
            len((json.dumps(response, ensure_ascii=False, indent=2) + "\n").encode())
            > config["max_output_bytes"]
        ):
            error = "Provider proposal exceeds the application response byte limit"
        else:
            try:
                compile(proposal, "<provider proposal>", "exec")
            except (ValueError, SyntaxError) as exc:
                error = f"Invalid proposal syntax: {exc}"
    if violations:
        error = "Provider exceeded the frozen aggregate billing bound"
    unmetered = entries > 0 and usage is None
    status = (
        "bound_violation"
        if violations
        else "unmetered"
        if unmetered
        else "failed"
        if error
        else "completed"
    )
    receipt = {
        "slot": path.name,
        "backend": config["backend"],
        "offline": config["backend"] == FIXTURE,
        "dispatch": start["submission"],
        "provider_identity": config["provider"]["identity"],
        "model": config["model"],
        "reasoning_effort": config["reasoning_effort"],
        "entered_calls": entries,
        "completed_calls": int(status == "completed"),
        "status": status,
        "started_at_utc": start["started_at_utc"],
        "ended_at_utc": datetime.now(timezone.utc).isoformat(),
        "usage": usage,
        "billable_upper": {"input": bounds["input"], "output": bounds["output"]}
        if unmetered
        else None,
        "bound_violations": violations,
        "error": error,
        "failure_stage": "before_entry" if not entries else "after_entry" if error else None,
        "raw_response": "response.json" if proposal is not None else None,
    }
    origin_path = path / "provider-origin.json"
    if origin_path.is_file():
        previous = m3_actor.read_json(origin_path)
        if {key: value for key, value in result.items() if key != "usage"} != {
            key: value for key, value in previous.items() if key != "usage"
        } or (previous.get("usage") is not None and previous["usage"] != usage):
            raise ValueError("Provider terminal differs from its previously preserved evidence")
        if previous.get("usage") is None and usage is not None:
            actor_batch._write(path / "provider-unmetered-origin.json", previous)
    if proposal is not None:
        actor_batch._write(path / "response.json", response)
    actor_batch._write(origin_path, result)
    atomic_json(path / "receipt.json", receipt)
    return receipt


def _provider_source(path: Path, config: dict) -> str | None:
    root = path.parent.parent
    with m3_actor._lock(root):
        if not (path / "receipt.json").is_file():
            raise ValueError(f"Actor slot has no terminal receipt: {path.name}")
        start = m3_actor.read_json(path / "dispatch.json")
        prompt = _bound_slot(path, config, start)
        receipt = m3_actor.read_json(path / "receipt.json")
        origin = m3_actor.read_json(path / "provider-origin.json")
        _verify_origin(origin, config, start, prompt)
        if any(
            receipt.get(key) != value
            for key, value in {
                "slot": path.name,
                "dispatch": start["submission"],
                "backend": start["backend"],
                "provider_identity": origin["identity"],
                "model": origin["model"],
                "reasoning_effort": origin["reasoning_effort"],
                "usage": origin.get("usage"),
                "entered_calls": origin["entered_calls"],
                "offline": config["backend"] == FIXTURE,
            }.items()
        ):
            raise ValueError("Terminal receipt differs from preserved provider evidence")
        if (
            receipt["status"] != "completed"
            or receipt["usage"] is None
            or origin.get("error") is not None
        ):
            return None
        source = m3_actor.source(path)
        if source != origin.get("source"):
            raise ValueError("Proposal differs from the preserved provider response")
        return source


def _submit(root: Path, slot: str, config: dict, send) -> dict:
    path = m3_actor._slot(root, slot)
    with m3_actor._lock(root):
        physical = m3_actor.status(root)
        state = _provider_status(physical, config)["provider_accounting"]
        if (path / "dispatch.json").exists() or (path / "receipt.json").exists():
            return {"status": "already_dispatched"}
        if state["bound_violations"] or any(
            value > state["remaining_uncommitted"][key]
            for key, value in config["provider"]["bounds"].items()
        ):
            return {"status": "budget_held"}
        if m3_actor.read_json(path / "slot.json")["actor"] != config:
            raise ValueError("Actor registration changed after prompt binding")
        start = m3_actor._reserve(root, path, config["backend"], str(uuid4()))
        prompt = _bound_slot(path, config, start)
    options = ({"disconnect_before_reply": True}
               if config.get("batch_allocation") == ledger.ROUTE_VALIDATION and slot == "disconnect" else {})
    try:
        result = send(config, "submit", submission=start["submission"], prompt=prompt, **options)
    except provider.BeforeSubmit as exc:
        result = {
            **provider.contract(config),
            "submission": start["submission"],
            "prompt": prompt,
            "state": "terminal",
            "entered_calls": 0,
            "error": str(exc),
            "usage": None,
        }
    except provider.TransportError as exc:
        return {"status": "submitted", "dispatch": start["submission"], "error": str(exc)}
    try:
        with m3_actor._lock(root):
            return _record_provider(path, config, start, result)
    except ValueError as exc:
        return {"status": "submitted", "dispatch": start["submission"], "error": str(exc)}


def _dispatch_bounded(root: Path, workers: int, blocks: list[str] | None, send) -> dict:
    config = _config(root)
    batch = ledger.bound_batch(root, config)
    with ledger.lock(batch) if batch is not None else nullcontext():
        if batch is not None:
            ledger.assert_batch_open(batch)
        selection = [
            row["slot"]
            for row in status(root)["slots"]
            if row["state"] == "ready" and (not blocks or row["block"] in blocks)
        ]
        if not selection:
            return {"status": "nothing_ready", "dispatches": {}, "accounting": status(root)}
        try:
            capability = provider.detect(config, send)
        except provider.TransportError as exc:
            capability = {"admitted": False, "error": str(exc)}
        if batch is not None and batch_status(
            batch, fixture=config["backend"] == FIXTURE,
        )["bound_violations"]:
            capability.update(
                admitted=False, reason="Existing provider bound violation requires reconciliation"
            )
        if not capability["admitted"]:
            return {
                "status": "blocked",
                "capability": capability,
                "eligible_slots": selection,
                "dispatches": {},
                "accounting": status(root),
            }
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {slot: pool.submit(_submit, root, slot, config, send) for slot in selection}
            dispatches = {slot: future.result() for slot, future in futures.items()}
        return {
            "status": "dispatched",
            "capability": capability,
            "dispatches": dispatches,
            "accounting": status(root),
        }


def _reconcile(root: Path, slot: str, send) -> dict:
    config = _config(root)
    batch = ledger.bound_batch(root, config)
    path = m3_actor._slot(root, slot)
    with ledger.lock(batch) if batch is not None else nullcontext(), m3_actor._lock(root):
        start_path = path / "dispatch.json"
        if not start_path.is_file():
            raise ValueError("This actor slot has no reserved submission to reconcile")
        start = m3_actor.read_json(start_path)
        receipt_path = path / "receipt.json"
        if receipt_path.is_file():
            receipt = m3_actor.read_json(receipt_path)
            if receipt["billable_upper"] is None:
                return receipt
        _bound_slot(path, config, start)
        try:
            result = send(config, "lookup", submission=start["submission"])
        except provider.TransportError as exc:
            return {"status": "unresolved", "dispatch": start["submission"], "error": str(exc)}
        return _record_provider(path, config, start, result)


def reconcile(root: Path, slot: str, *, fixture_transport=None) -> dict:
    """Look up the original provider identity without retrying a submission."""
    backend = _config(root)["backend"]
    if backend == FIXTURE and fixture_transport is not None:
        return _reconcile(root, slot, fixture_transport)
    if backend != BOUNDED or fixture_transport is not None:
        raise ValueError(LIVE_BLOCKER)
    return _reconcile(root, slot, provider.request)


def capabilities(root: Path) -> dict:
    """Check the registered live route without a submit or lookup operation."""
    config = _config(root)
    if config["backend"] != BOUNDED:
        return {"admitted": False, "reason": LIVE_BLOCKER}
    ledger.bind(root, config)
    try:
        return provider.detect(config, provider.request)
    except provider.TransportError as exc:
        return {"admitted": False, "error": str(exc)}


def dispatch_ready(
    root: Path,
    workers: int = 2,
    blocks: list[str] | None = None,
    *,
    fixture_transport=None,
) -> dict:
    """Dispatch only with enforceable live bounds and an available reservation."""
    if not 1 <= workers <= 4:
        raise ValueError("Actor concurrency must be between one and four")
    config = _config(root)
    if fixture_transport is not None:
        if config["backend"] != FIXTURE:
            raise ValueError("Fixture transport requires an explicit offline provider journal")
        return _dispatch_bounded(root, workers, blocks, fixture_transport)
    if config["backend"] == BOUNDED:
        return _dispatch_bounded(root, workers, blocks, provider.request)
    accounting = status(root)
    return {
        "status": "blocked",
        "reason": LIVE_BLOCKER,
        "eligible_slots": [
            row["slot"]
            for row in accounting["slots"]
            if row["state"] == "ready" and (not blocks or row["block"] in blocks)
        ],
        "dispatches": {},
        "accounting": accounting,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("capabilities")
    totals = commands.add_parser("batch-status")
    totals.add_argument("--ledger", type=Path, required=True)
    ready = commands.add_parser("dispatch-ready")
    ready.add_argument("--workers", type=int, default=2)
    ready.add_argument("--block", action="append")
    lookup = commands.add_parser("reconcile")
    lookup.add_argument("--slot", required=True)
    args = parser.parse_args()
    if args.command == "batch-status":
        result = batch_status(args.ledger)
    else:
        if args.output_root is None:
            parser.error("--output-root is required for this command")
        if args.command == "reconcile":
            result = reconcile(args.output_root, args.slot)
        elif args.command == "capabilities":
            result = capabilities(args.output_root)
        elif args.command == "status":
            result = status(args.output_root)
        else:
            result = dispatch_ready(args.output_root, args.workers, args.block)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(
        result.get("status") == "blocked"
        or (args.command == "capabilities" and not result["admitted"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
