from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from cap_harness.artifacts import atomic_json
from geoevo import open_actor


def _root(tmp_path, backend="offline"):
    config = json.loads(open_actor.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    atomic_json(tmp_path / "registration.json", {"actor": {**config, "backend": backend}})
    return tmp_path


def _register(root, slot="B1-A-Q1", prompt="Use the public tool feedback"):
    return open_actor.register(root, slot, prompt, block="B1", arm="A", kind="Q1")


def test_blocked_live_dispatch_preserves_all_budget_and_prompts(tmp_path):
    root = _root(tmp_path, "codex exec")
    path = _register(root)

    result = open_actor.dispatch_ready(root)

    assert result["status"] == "blocked"
    assert result["eligible_slots"] == [path.name]
    assert result["dispatches"] == {}
    assert not (path / "dispatch.json").exists()
    assert result["accounting"]["real_submitted_slots"] == 0
    assert result["accounting"]["held_live_budget"] == {
        "calls": 36,
        "input": 1800000,
        "output": 360000,
    }
    with pytest.raises(ValueError, match="explicit offline"):
        open_actor.record_offline(root, path.name, dispatch="fixture", source="pass")


def test_resume_requires_matching_receipt_and_preserves_raw_proposal(tmp_path):
    root = _root(tmp_path)
    path = _register(root)
    untouched = _register(root, "B1-B-Q1")
    assert _register(root) == path
    with pytest.raises(ValueError, match="prompt or assignment changed"):
        _register(root, prompt="A different prompt")

    open_actor.reserve_offline(root, path.name, "fixture-1")

    state = open_actor.status(root)
    assert state["submitted_pending_slots"] == [path.name]
    assert state["unsubmitted_slots"] == [untouched.name]
    assert state["offline_exercise"]["inflight_upper"] == {"input": 50000, "output": 10000}
    assert state["offline_exercise"]["total_upper"] == {"input": 1800000, "output": 360000}
    with pytest.raises(ValueError, match="no terminal receipt"):
        open_actor.source(path)
    with pytest.raises(ValueError, match="reserved actor submission"):
        open_actor.record_offline(root, path.name, dispatch="fixture-other", source="pass")
    with pytest.raises(ValueError, match="already registered"):
        open_actor.reserve_offline(root, untouched.name, "fixture-1")

    usage = {"input": 4000, "output": 2200, "reasoning_output": 1600}
    open_actor.record_offline(root, path.name, dispatch="fixture-1", source="pass", usage=usage)

    assert open_actor.source(path) == "pass"
    with pytest.raises(ValueError, match="already received"):
        open_actor.record_offline(root, path.name, dispatch="fixture-1", source="pass")
    state = open_actor.status(root)
    assert state["submitted_pending_slots"] == []
    assert state["offline_exercise"]["measured"] == {"input": 4000, "output": 2200}
    assert state["offline_exercise"]["total_upper"] == {"input": 1754000, "output": 352200}
    assert state["real_model_usage"] == {"input": 0, "output": 0}


def test_terminal_failures_keep_measured_usage_or_charge_both_registered_bounds(tmp_path):
    root = _root(tmp_path)
    paths = [_register(root, f"B1-A-Q{i}") for i in range(1, 4)]
    open_actor.record_offline(root, paths[0].name, dispatch="s1", error="terminal failure")
    open_actor.record_offline(
        root,
        paths[1].name,
        dispatch="s2",
        error="terminal failure after entry",
        usage={"input": 1000, "output": 250, "reasoning_output": 125},
    )
    open_actor.record_offline(
        root,
        paths[2].name,
        dispatch="s3",
        entered=False,
        error="verified before entry",
    )

    assert all(open_actor.source(path) is None for path in paths)
    exercise = open_actor.status(root)["offline_exercise"]
    assert exercise["entered_calls"] == 2
    assert exercise["completed_calls"] == 0
    assert exercise["measured"] == {"input": 1000, "output": 250}
    assert exercise["terminal_unmetered_upper"] == {"input": 50000, "output": 10000}
    assert exercise["total_upper"] == {"input": 1701000, "output": 340250}


def test_out_of_bounds_usage_is_rejected_before_any_receipt(tmp_path):
    root = _root(tmp_path)
    path = _register(root)
    with pytest.raises(ValueError, match="offline bound"):
        open_actor.record_offline(
            root,
            path.name,
            dispatch="s1",
            source="pass",
            usage={"input": 123, "output": 10_001, "reasoning_output": 10_000},
        )
    assert not (path / "dispatch.json").exists()


def test_prompt_or_submission_mismatch_stops_source_intake(tmp_path):
    root = _root(tmp_path)
    path = _register(root)
    open_actor.record_offline(root, path.name, dispatch="s1", source="pass")
    (path / "prompt.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="differs from effective"):
        open_actor.source(path)


def test_duplicate_reservation_is_atomic_under_concurrency(tmp_path):
    root = _root(tmp_path)
    path = _register(root)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(open_actor.reserve_offline, root, path.name, f"s{i}") for i in range(2)
        ]
    assert len([future for future in futures if future.exception() is None]) == 1
    assert isinstance(
        next(future.exception() for future in futures if future.exception()), ValueError
    )
