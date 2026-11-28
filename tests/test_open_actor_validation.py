"""Exercise the two-slot route registry with a local subprocess test double."""

import sys

import pytest

from geoevo import open_actor, open_budget
from geoevo import open_actor_provider as provider
from geoevo import open_actor_validation as validation
from geoevo.alignment_study import freeze_json
from geoevo.m3_supplement import read

BRIDGE = """
import json
from pathlib import Path
import sys

store = Path(sys.argv[1])
packet = json.load(sys.stdin)
operation = packet.pop("operation")
journal = store / "events.jsonl"
if operation == "capabilities":
    packet.update(dict.fromkeys(sys.argv[2:], True))
    print(json.dumps(packet))
else:
    submission = packet["submission"]
    with journal.open("a") as handle:
        print(json.dumps([operation, submission]), file=handle)
    terminal = store / f"{submission}.json"
    if operation == "submit":
        assert set(packet) == {"protocol", "identity", "model", "reasoning_effort",
                               "bounds", "submission", "prompt"}
        assert not terminal.exists()
        packet.update(state="terminal", entered_calls=1, usage=dict(input=180, output=61,
                                                                     reasoning_output=19, cached_input=40),
                      source="def answer(): return 5")
        terminal.write_text(json.dumps(packet))
    if operation == "lookup" and (store / "unmetered").exists():
        result = json.loads(terminal.read_text())
        result["usage"] = None
        print(json.dumps(result), flush=True)
    else:
        print(terminal.read_text(), flush=True)
"""


def _provider(tmp_path, *, bounds=provider.VALIDATION_SUBMISSION_LIMITS, all_capabilities=True):
    bridge = tmp_path / "bridge.py"
    bridge.write_text(BRIDGE)
    registered = tmp_path / "local.json"
    runtime_capabilities = provider.REQUIRED_CAPABILITIES if all_capabilities else provider.REQUIRED_CAPABILITIES[:-1]
    actor = {"model": "fixture-model", "reasoning_effort": "none", "timeout_s": 10,
             "provider": {"identity": "fixture-bridge-instance", "bounds": bounds,
                          "command": [sys.executable, str(bridge), str(tmp_path), *runtime_capabilities]}}
    freeze_json(registered, {"actor": actor, "runtime": "fixture-subprocess-v1", "cost_scope": "local",
                             "authority_ref": "offline test transport", "capability_evidence": "capabilities.json"})
    freeze_json(tmp_path / "capabilities.json", {
        **provider.contract(actor), **dict.fromkeys(provider.REQUIRED_CAPABILITIES, True),
    })
    return registered


def _parent(tmp_path):
    parent = tmp_path / "parent.json"
    freeze_json(parent, {"status": "closed", "unresolved": 0, "inflight": 0, "outstanding_reservation": 0,
                         "project_remaining": {"physical_launches": 3_434, "experiment_actor_entries": 440,
                                               "input": 24_000_000, "output": 4_000_000}})
    return parent


def _prepare(tmp_path, **kwargs):
    root = tmp_path / "verification"
    approval = tmp_path / "approval.json"
    prepared = validation.prepare(root, _provider(tmp_path, **kwargs), _parent(tmp_path), "offline-contract-fixture")
    freeze_json(approval, {"registration": prepared["registration"], "approved_by": "testing",
                           "approval_ref": "temporary offline test journal"})
    return root, approval, prepared


def test_original_submission_disconnect_and_metering_are_reconciled(tmp_path):
    root, approval, prepared = _prepare(tmp_path)
    assert prepared["reserved"] == 0 and not (root / "budget.json").exists()
    assert validation.authorize(root, approval)["reserved"] == {"calls": 2, "input": 8_000, "output": 2_048}
    normal = validation.advance(root, "normal")["dispatches"]["normal"]
    offline = validation.advance(root, "disconnect")["dispatches"]["disconnect"]
    assert normal["status"] == "completed" and offline["status"] == "submitted"
    assert offline["error"] == "Validation disconnected the provider reply channel before terminal delivery"
    assert not (root / "actors/disconnect/receipt.json").exists()
    assert (tmp_path / f"{offline['dispatch']}.json").is_file()
    assert open_actor.status(root)["provider_accounting"]["inflight_upper"] == provider.VALIDATION_SUBMISSION_LIMITS
    with pytest.raises(ValueError, match="original submissions"):
        validation.settle(root)
    unmetered = tmp_path / "unmetered"
    unmetered.touch()
    unknown = validation.advance(root, "disconnect")
    assert unknown["status"] == "unmetered" and unknown["dispatch"] == offline["dispatch"]
    with pytest.raises(ValueError, match="aggregate usage"):
        validation.settle(root)
    unmetered.unlink()
    assert validation.advance(root, "disconnect")["status"] == "completed"
    assert validation.advance(root, "disconnect")["dispatch"] == offline["dispatch"]
    assert (tmp_path / "events.jsonl").read_text().count('"submit"') == 2
    assert (tmp_path / "events.jsonl").read_text().count(f'["lookup", "{offline["dispatch"]}"]') == 2
    settled = validation.settle(root)
    assert settled["states"] == {"compliant": 2, "failed": 0, "violation": 0, "not_started": 0}
    assert {key: settled["real_usage"][key] for key in ("experiment_actor_entries", "input", "output")} == {
        "experiment_actor_entries": 2, "input": 360, "output": 122,
    }
    assert open_budget.closed_project_balance(settled) == {
        "physical_launches": 3_434, "experiment_actor_entries": 438, "input": 23_999_640, "output": 3_999_878,
    }


def test_validation_requires_actual_capability_and_fixed_prompt(tmp_path):
    root, approval, _prepared = _prepare(tmp_path, all_capabilities=False)
    denied = validation.authorize(root, approval)
    assert denied["state"] == "provider_blocked"
    assert denied["capabilities"]["missing_enforcement"] == ["tool_free_public_prompt"]
    assert not (root / "budget.json").exists() and not (tmp_path / "events.jsonl").exists()
    with pytest.raises(FileNotFoundError):
        validation.advance(root, "normal")


def test_validation_rejects_overlarge_cap_and_prompt_substitution(tmp_path):
    excessive = tmp_path / "excessive"
    excessive.mkdir()
    with pytest.raises(ValueError, match="per-submission"):
        _prepare(excessive, bounds={"calls": 1, "input": 4_001, "output": 1_024})
    root, approval, _prepared = _prepare(tmp_path)
    validation.authorize(root, approval)
    changed = root / "actors/normal/prompt.txt"
    changed.write_text("This source is outside the authorized test")
    with pytest.raises(ValueError, match="changed for normal"):
        validation.advance(root, "normal")
    assert not (tmp_path / "events.jsonl").exists()
    changed.write_text(validation.PROMPTS["normal"])
    assert validation.advance(root, "normal")["dispatches"]["normal"]["status"] == "completed"
    with pytest.raises(ValueError, match="remained unstarted"):
        validation.settle(root)
    closed = validation.settle(root, reason="offline early stop")
    assert read(root / "budget.json") == closed
    assert closed["registered"] == 2
    assert closed["states"] == {"compliant": 1, "failed": 0, "violation": 0, "not_started": 1}
