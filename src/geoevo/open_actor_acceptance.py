"""Exercise the bounded actor lifecycle with local receipts and no model traffic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo import open_actor
from geoevo import open_actor_provider as provider
from geoevo.m3_actor import read_json

USAGE = {"input": 4_000, "output": 2_200, "reasoning_output": 1_600, "cached_input": 1_500}
SOURCE = "def q(report):\n    return True\n"


class FixtureProvider:
    def __init__(self):
        self.results: dict[str, dict] = {}
        self.submissions: list[str] = []
        self.lookups: list[str] = []
        self.billing_capable = True

    def __call__(self, config, operation, **packet):
        registered = provider.contract(config)
        if operation == "capabilities":
            return {
                **registered,
                **dict.fromkeys(provider.REQUIRED_CAPABILITIES, True),
                "all_entries_including_retries": self.billing_capable,
            }
        submission = packet["submission"]
        if operation == "lookup":
            self.lookups.append(submission)
            return self.results[submission]
        assert operation == "submit" and submission not in self.submissions
        self.submissions.append(submission)
        prompt = packet["prompt"]
        if prompt == "before-submit":
            raise provider.BeforeSubmit("Fixture process failed before it could submit")
        result = {
            **registered,
            **packet,
            "state": "terminal",
            "entered_calls": 2 if prompt == "disconnect" else 1,
            "usage": None if prompt == "terminal-unmetered" else USAGE,
            "source": "def q(report)" if prompt == "invalid-source" else SOURCE,
        }
        self.results[submission] = result
        if prompt == "disconnect":
            raise provider.TransportError("Fixture disconnected after two model entries")
        return result


def run(root: Path) -> dict:
    root.mkdir(parents=True, exist_ok=False)
    config = {
        **read_json(open_actor.DEFAULT_CONFIG),
        "backend": open_actor.FIXTURE,
        "max_calls": 8,
        "max_model_input": 400_000,
        "max_model_output": 80_000,
        "provider": {
            "identity": "local-test-double",
            "bounds": {"calls": 2, "input": 50_000, "output": 10_000},
        },
    }
    atomic_json(root / "registration.json", {"actor": config})
    bridge = FixtureProvider()

    def register(slot, block):
        return open_actor.register(root, slot, slot, block=block, arm="A", kind="Q1")

    def snapshot(name, value):
        atomic_json(root / f"{name}.json", value)
        return value

    normal = register("normal", "first")
    before = register("before-submit", "first")
    disconnected = register("disconnect", "first")
    unmetered = register("terminal-unmetered", "second")
    invalid = register("invalid-source", "second")
    independent = register("independent", "independent")
    bridge.billing_capable = False
    blocked = snapshot(
        "capability-rejected", open_actor.dispatch_ready(root, fixture_transport=bridge)
    )
    assert blocked["status"] == "blocked" and not blocked["dispatches"] and not bridge.submissions
    bridge.billing_capable = True

    first = snapshot(
        "first-dispatch",
        open_actor.dispatch_ready(root, workers=1, blocks=["first"], fixture_transport=bridge),
    )
    assert first["dispatches"][normal.name]["status"] == "completed"
    assert first["dispatches"][before.name]["entered_calls"] == 0
    assert first["dispatches"][disconnected.name]["status"] == "submitted"
    assert (
        first["accounting"]["provider_accounting"]["inflight_upper"] == config["provider"]["bounds"]
    )
    assert open_actor.source(normal) == SOURCE and open_actor.source(before) is None
    try:
        open_actor.source(disconnected)
    except ValueError as exc:
        assert "no terminal receipt" in str(exc)
    else:
        raise AssertionError("Unresolved submission exposed a candidate")

    repeated = snapshot(
        "duplicate-dispatch",
        open_actor.dispatch_ready(root, blocks=["first"], fixture_transport=bridge),
    )
    assert repeated["status"] == "nothing_ready" and len(bridge.submissions) == 3
    other = snapshot(
        "independent-dispatch",
        open_actor.dispatch_ready(root, blocks=["independent"], fixture_transport=bridge),
    )
    assert list(other["dispatches"]) == [independent.name]
    assert other["accounting"]["submitted_pending_slots"] == [disconnected.name]
    original = read_json(disconnected / "dispatch.json")["submission"]
    actual = bridge.results[original]
    bridge.results[original] = {**actual, "prompt": "wrong prompt"}
    try:
        open_actor.reconcile(root, disconnected.name, fixture_transport=bridge)
    except ValueError as exc:
        assert "effective prompt" in str(exc)
        assert open_actor.status(root)["submitted_pending_slots"] == [disconnected.name]
    else:
        raise AssertionError("Wrong-prompt origin was accepted")
    bridge.results[original] = actual
    recovered = snapshot(
        "recovered-by-identity",
        open_actor.reconcile(root, disconnected.name, fixture_transport=bridge),
    )
    assert recovered["dispatch"] == original and recovered["entered_calls"] == 2
    assert (
        not open_actor.status(root)["submitted_pending_slots"]
        and open_actor.source(disconnected) == SOURCE
    )

    failures = snapshot(
        "failure-dispatch",
        open_actor.dispatch_ready(root, workers=1, blocks=["second"], fixture_transport=bridge),
    )
    assert failures["dispatches"][unmetered.name]["status"] == "unmetered"
    assert failures["dispatches"][invalid.name]["status"] == "failed"
    assert all(open_actor.source(path) is None for path in (unmetered, invalid))
    charges = failures["accounting"]["provider_accounting"]
    assert charges["terminal_unmetered_upper"] == {"calls": 0, "input": 50_000, "output": 10_000}
    assert charges["measured"] == {"calls": 6, "input": 16_000, "output": 8_800}

    late = read_json(unmetered / "dispatch.json")["submission"]
    bridge.results[late] = {**bridge.results[late], "usage": USAGE}
    op = snapshot(
        "recovered-metering", open_actor.reconcile(root, unmetered.name, fixture_transport=bridge)
    )
    assert op["status"] == "completed" and open_actor.source(unmetered) == SOURCE
    end = snapshot("settled", open_actor.status(root))
    charges = end["provider_accounting"]
    assert charges["measured"] == {"calls": 6, "input": 20_000, "output": 11_000}
    assert all(
        not value
        for key in ("inflight_upper", "terminal_unmetered_upper")
        for value in charges[key].values()
    )
    assert end["real_submitted_slots"] == 0 and end["real_model_usage"] == {"input": 0, "output": 0}
    assert len(bridge.submissions) == 6 and bridge.lookups == [original, original, late]
    return snapshot(
        "report",
        {
            "status": "passed",
            "kind": "offline_fixture",
            "checked_slots": 6,
            "real_actor_entries": 0,
            "real_model_usage": end["real_model_usage"],
            "submissions_and_retries_fixture_only": charges["measured"],
            "fixture_actual_submission_identities": bridge.submissions,
            "fixture_reconciliation_lookup_identities": bridge.lookups,
            "cases": {row["slot"]: row["state"] for row in end["slots"]},
            "initial_missing_capability_blocked": True,
            "duplicate_dispatch_avoided": True,
            "wrong_prompt_rejected": True,
            "independent_slot_dispatched_while_first_unresolved": True,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output_root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
