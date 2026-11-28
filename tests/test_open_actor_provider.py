from pathlib import Path

import pytest

from cap_harness.artifacts import atomic_json
from geoevo import open_actor, open_budget, open_compare, open_task
from geoevo import open_actor_ledger as ledger
from geoevo.experiments import ExperimentRequest
from geoevo.m3_actor import read_json
from geoevo.open_actor_acceptance import FixtureProvider, run


def test_bounded_actor_acceptance(tmp_path):
    assert run(tmp_path / "exercise")["status"] == "passed"


def _fixture_config(calls, *, call_bound):
    return {
        **read_json(open_actor.DEFAULT_CONFIG),
        "backend": open_actor.FIXTURE,
        "max_calls": calls,
        "provider": {
            "identity": "fixture",
            "bounds": {"calls": call_bound, "input": 50000, "output": 10000},
        },
    }


def _queue(root: Path, config):
    atomic_json(root / "registration.json", {"actor": config})
    for prompt in ("disconnect", "normal"):
        open_actor.register(root, prompt, prompt, block=prompt, kind="Q1", arm="A")


def test_unknown_entry_holds_subsequent_admission(tmp_path):
    _queue(tmp_path, _fixture_config(2, call_bound=2))
    transport = FixtureProvider()
    first = open_actor.dispatch_ready(tmp_path, blocks=["disconnect"], fixture_transport=transport)
    assert first["accounting"]["provider_accounting"]["inflight_upper"]["calls"] == 2
    another = open_actor.dispatch_ready(tmp_path, fixture_transport=transport)
    assert another["dispatches"]["normal"]["status"] == "budget_held"
    assert len(transport.submissions) == 1


def test_provider_overage_is_preserved_and_blocks_new_submissions(tmp_path):
    _queue(tmp_path, _fixture_config(3, call_bound=1))
    transport = FixtureProvider()
    open_actor.dispatch_ready(tmp_path, blocks=["disconnect"], fixture_transport=transport)
    overage = open_actor.reconcile(tmp_path, "disconnect", fixture_transport=transport)
    assert overage["entered_calls"] == 2 and overage["bound_violations"] == ["calls"]
    status = open_actor.status(tmp_path)
    assert status["provider_accounting"]["measured"]["calls"] == 2
    assert not status["submitted_pending_slots"]
    assert open_actor.source(tmp_path / "actors/disconnect") is None
    next_result = open_actor.dispatch_ready(tmp_path, fixture_transport=transport)
    assert next_result["dispatches"]["normal"]["status"] == "budget_held"
    assert len(transport.submissions) == 1


@pytest.mark.parametrize(("usage", "channel"), [
    ({"input": 50_001, "cached_input": 48_000, "output": 9_000}, "input"),
    ({"input": 21_000, "output": 10_001, "reasoning_output": 6500}, "output"),
])
def test_original_terminal_charges_aggregate_tokens_including_details(tmp_path, usage, channel):
    _queue(tmp_path, _fixture_config(3, call_bound=1))
    transport = FixtureProvider()
    open_actor.dispatch_ready(tmp_path, blocks=["disconnect"], fixture_transport=transport)
    original, = transport.submissions
    transport.results[original].update(usage=usage, entered_calls=1)
    row = open_actor.reconcile(tmp_path, "disconnect", fixture_transport=transport)
    assert row["dispatch"] == original and row["bound_violations"] == [channel]
    assert open_actor.source(tmp_path / "actors/disconnect") is None
    blocked = open_actor.dispatch_ready(tmp_path, fixture_transport=transport)
    measured = blocked["accounting"]["provider_accounting"]["measured"]
    assert measured == {"calls": 1, **{key: usage[key] for key in ("input", "output")}}
    assert blocked["dispatches"]["normal"]["status"] == "budget_held"
    assert transport.submissions == transport.lookups == [original]


def test_over_bound_entry_can_recover_its_missing_usage(tmp_path):
    _queue(tmp_path, _fixture_config(3, call_bound=1))
    transport = FixtureProvider()
    open_actor.dispatch_ready(tmp_path, blocks=["disconnect"], fixture_transport=transport)
    original = transport.submissions[0]
    actual = transport.results[original]
    transport.results[original] = {**actual, "usage": None}
    first = open_actor.reconcile(tmp_path, "disconnect", fixture_transport=transport)
    assert first["status"] == "bound_violation" and first["billable_upper"]["input"] == 50000
    transport.results[original] = actual
    second = open_actor.reconcile(tmp_path, "disconnect", fixture_transport=transport)
    assert second["status"] == "bound_violation" and second["usage"] == actual["usage"]
    accounting = open_actor.status(tmp_path)["provider_accounting"]
    assert accounting["terminal_unmetered_upper"] == {"calls": 0, "input": 0, "output": 0}
    assert accounting["measured"]["calls"] == 2 and accounting["bound_violations"] == ["disconnect"]
    assert open_actor.source(tmp_path / "actors/disconnect") is None
    assert transport.submissions == [original] and transport.lookups == [original, original]


def test_batch_requires_closed_parent_distinct_roots_and_live_slots(tmp_path):
    budgets = dict(calls=440, input=24_000_000, output=4_000_000)
    atomic_json(
        tmp_path / "parent.json",
        {
            "status": "closed",
            "project_remaining_uncommitted": {
                ledger.PROJECT_FIELDS[name]: value for name, value in budgets.items()
            },
        },
    )
    batch = tmp_path / "actor-ledger.json"
    registration = {
        "schema": 1,
        "limits": ledger.LIMITS,
        "allocations": ledger.ALLOCATIONS,
        "parent_budget": "parent.json",
        "project_remaining_at_start": budgets,
        "journals": {key: key for key in ledger.ALLOCATIONS},
    }
    atomic_json(batch, registration)
    assert open_actor.batch_status(batch)["remaining_uncommitted"] == ledger.LIMITS
    with pytest.raises(ValueError, match="must be active"):
        ledger.assert_batch_open(batch)
    atomic_json(tmp_path / "budget.json", {"status": "active"})
    ledger.assert_batch_open(batch)
    atomic_json(batch, {**registration, "journals": dict.fromkeys(ledger.ALLOCATIONS, "probes")})
    with pytest.raises(ValueError, match="distinct directories"):
        open_actor.batch_status(batch)
    atomic_json(batch, registration)
    atomic_json(
        tmp_path / "probes/registration.json",
        {
            "actor": {
                **_fixture_config(2, call_bound=1),
                "max_model_input": 100_000,
                "max_model_output": 20_000,
                "batch_ledger": str(batch),
                "batch_allocation": "probes",
            }
        },
    )
    with pytest.raises(ValueError, match="live actor journal"):
        open_actor.batch_status(batch)


def test_learning_attempts_charge_the_parent_physical_journal(tmp_path, monkeypatch):
    root = tmp_path / "learning"
    root.mkdir()
    batch = tmp_path / "actor-ledger.json"
    physical = read_json(Path("configs/geoevo/framework-integration-pilot.json"))
    balance = physical["project_remaining_at_start"]
    atomic_json(tmp_path / "parent.json", {"status": "closed", "project_remaining": balance})
    atomic_json(batch, {
        "schema": 1, "limits": ledger.LIMITS, "allocations": ledger.ALLOCATIONS,
        "parent_budget": "parent.json",
        "project_remaining_at_start": {name: balance[key] for name, key in ledger.PROJECT_FIELDS.items()},
        "journals": {name: name for name in ledger.ALLOCATIONS},
    })
    atomic_json(tmp_path / open_budget.CONFIG, {**physical, "formal_excluded_seeds": []})
    atomic_json(tmp_path / "budget.json", {"status": "active"})
    actor = {**read_json(open_actor.DEFAULT_CONFIG), "backend": open_actor.BOUNDED,
             "batch_allocation": "learning", "batch_ledger": str(batch)}
    config = {"actor": actor, "workers": 1}
    launched = []
    monkeypatch.setattr(open_compare, "run", lambda request, *args, **kwargs: launched.append(request.slot))
    for allocation in ("shared", "initial_complete", "same_u_empty"):
        open_compare._panel(root, config, open_task, root / allocation, allocation,
                            [(ExperimentRequest(allocation), "pass")])
    assert launched == ["shared", "initial_complete", "same_u_empty"]
    assert {row["allocation"] for row in open_budget._entries(tmp_path).values()} == {
        "three_arm", "initial_completion", "empty_completion",
    }
    assert not (root / open_budget.DISPATCH).exists()
    atomic_json(tmp_path / "budget.json", {"status": "closed"})
    with pytest.raises(ValueError, match="must be active"):
        open_compare._panel(root, config, open_task, root / "after-close", "learning",
                            [(ExperimentRequest("later"), "pass")])
    assert len(launched) == 3
