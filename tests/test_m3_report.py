"""Regressions for accepting detached M3 comparison receipts."""

from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo.m3_report import actor_cost, verified_rollout


def test_actor_audit_requires_the_submitted_prompt_and_isolation(tmp_path: Path) -> None:
    packet = tmp_path / "B1-A-q"
    packet.mkdir()
    config = {"backend": "codex exec", "model": "actor", "reasoning_effort": "high"}
    bindings = {packet.name: ("B1", "A", "q")}
    atomic_json(packet / "slot.json", {"slot": packet.name, "block": "B1", "arm": "A", "kind": "q"})
    atomic_json(packet / "dispatch.json", {"slot": packet.name, "backend": config["backend"]})
    atomic_json(packet / "cli.json", {"version": "codex-cli test"})
    atomic_json(packet / "isolation.json", {"valid": True})
    prompt = b"public prompt"
    (packet / "prompt.txt").write_bytes(prompt)
    (packet / "submitted-prompt.txt").write_bytes(prompt)
    atomic_json(
        packet / "receipt.json",
        {
            **config,
            "dispatch": "terminal-thread",
            "input_bytes": len(prompt),
            "entered_calls": 1,
            "completed_calls": 1,
            "usage": None,
            "wall_s": 1,
        },
    )

    assert actor_cost(tmp_path, 1, config, bindings)["auditable"]
    (packet / "isolation.json").unlink()
    assert not actor_cost(tmp_path, 1, config, bindings)["auditable"]
    atomic_json(packet / "isolation.json", {"valid": True})
    (packet / "submitted-prompt.txt").unlink()
    assert not actor_cost(tmp_path, 1, config, bindings)["auditable"]


def test_rollout_audit_requires_matching_native_outcome(tmp_path: Path) -> None:
    slot = tmp_path / "one"
    relative = Path("one/0001/run-fixture")
    run = tmp_path / relative
    (run / "source").mkdir(parents=True)
    request = {"slot": "one", "seed": 1, "partition": "confirmation"}
    outcome = {
        "program_ok": True,
        "task_success": True,
        "steps_executed": 20,
        "simulator_duration_s": 1.0,
        "termination_reason": "task_succeeded",
        "finalization_errors": [],
    }
    pair = {
        "case_id": "one",
        "run_id": "run-fixture",
        "seed": 1,
        "actual_q": "empty",
        "actual_u": "feedback",
        "q_started": True,
        "u_started": True,
        "constraints": [],
        "failure_reason": None,
        "failed_phase": None,
        "environment_closed": True,
        "tool_calls": 3,
    }
    row = {**request, **pair, **outcome, "run_dir": str(relative), "status": "completed"}
    path = slot / "receipt.json"
    atomic_json(path, row)
    atomic_json(slot / "request.json", request)
    atomic_json(run / "run.json", {"run_id": pair["run_id"], "seed": 1})
    atomic_json(
        run / "pair.json",
        {**pair, "planned": request, "host_evaluation": {"endpoint_success": True}},
    )
    atomic_json(run / "outcome.json", outcome)
    for program in (slot / "program.py", run / "source/program.py"):
        program.write_text("result = True\n", encoding="utf-8")

    assert verified_rollout(path, row)
    assert not verified_rollout(path, {**row, "steps_executed": 21})
    (run / "outcome.json").unlink()
    assert not verified_rollout(path, row)
