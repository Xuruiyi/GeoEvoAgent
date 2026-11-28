"""Verify the retainer pilot's actor admission and two offline budget journals."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

from cap_harness.artifacts import atomic_json
from geoevo import open_actor
from geoevo.open_actor_audit import _codex, audit

PROBES = {"experiment_actor_entries": 2, "input": 100_000, "output": 20_000}
LEARNING = {"experiment_actor_entries": 36, "input": 1_800_000, "output": 360_000}
CHANNELS = ("input", "output")
FIXTURE_SOURCE = "def candidate():\n    return None\n"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _expect_rejected(action, message: str) -> str:
    try:
        action()
    except ValueError as exc:
        if message in str(exc):
            return str(exc)
        raise
    raise ValueError(f"Expected rejection: {message}")


def _permissions() -> dict:
    home = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
    path = home / "config.toml"
    try:
        import tomllib
    except ModuleNotFoundError:
        config = None
    else:
        config = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    env_names = (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "AZURE_OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "DEEPSEEK_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AWS_PROFILE",
        "AWS_ACCESS_KEY_ID",
        "OLLAMA_HOST",
    )
    return {
        "codex_model_provider_config_checked": config is not None,
        "codex_explicit_model_provider": (config or {}).get("model_provider"),
        "codex_custom_model_provider_registered": bool(config.get("model_providers"))
        if config is not None
        else None,
        "provider_environment_presence": [
            {"name": name, "present": bool(os.environ.get(name))} for name in env_names
        ],
        "installed_commands": [
            {"name": name, "available": bool(shutil.which(name))}
            for name in ("codex", "claude", "ollama", "llama-server", "vllm", "aws", "gcloud")
        ],
        "other_experiment_provider_permission": "not established by the project registration",
        "new_provider_submissions": 0,
    }


def _local_protocol() -> dict:
    with tempfile.TemporaryDirectory(prefix="retainer-codex-protocol-") as directory:
        work = Path(directory)
        generated = _codex(
            work, "app-server", "generate-json-schema", "--experimental", "--out", directory
        )
        if generated.returncode:
            raise RuntimeError("Could not inspect the installed experimental app-server schema")
        schemas = []
        for name in (
            "ThreadStartParams",
            "TurnStartParams",
            "TurnInterruptParams",
            "ThreadReadParams",
            "TurnStartedNotification",
            "TurnCompletedNotification",
            "ThreadTokenUsageUpdatedNotification",
            "ThreadSampleParams",
            "ThreadSampleResponse",
            "ThreadSampleCancelParams",
        ):
            props = _read(work / "v2" / f"{name}.json")["properties"]
            schemas.append({"schema": name, "fields": sorted(props)})
        strict = []
        for setting in (
            "model_providers.openai.request_max_retries=0",
            "model_providers.openai.stream_max_retries=0",
            "features.shell_tool=false",
            "features.multi_agent=false",
            'web_search="disabled"',
        ):
            result = _codex(
                work, "app-server", "--print-startup-config", "--strict-config", "-c", setting
            )
            output = result.stdout + result.stderr
            strict.append(
                {
                    "setting": setting,
                    "accepted": result.returncode == 0,
                    "built_in_override_rejected": "built-in" in output or "reserved" in output,
                }
            )
    return {"experimental_schemas": schemas, "strict_startup_probes": strict}


def _register(root: Path, number: int) -> str:
    slot = f"fixture-{number}"
    open_actor.register(
        root, slot, "Synthetic public source-only request.", block="fixture", arm="A", kind="Q1"
    )
    return slot


def _fixture(root: Path, actor: dict, cap: dict) -> dict:
    config = dict(
        actor,
        max_calls=cap["experiment_actor_entries"],
        max_model_input=cap["input"],
        max_model_output=cap["output"],
    )
    live = root / "held-live"
    atomic_json(live / "registration.json", {"actor": config})
    ready = _register(live, 1)
    held = open_actor.dispatch_ready(live)
    if (held["status"], held["eligible_slots"], held["dispatches"]) != ("blocked", [ready], {}):
        raise ValueError("The real dispatch entry did not hold this journal")
    atomic_json(live / "dispatch-ready.json", held)

    offline = root / "offline"
    atomic_json(offline / "registration.json", {"actor": {**config, "backend": open_actor.OFFLINE}})
    first, second = [_register(offline, number) for number in (1, 2)]
    open_actor.reserve_offline(offline, first, "synthetic-first")
    pending = open_actor.dispatch_ready(offline)
    atomic_json(offline / "pending.json", pending)
    pending_account = pending["accounting"]
    limit = {channel: cap[channel] for channel in CHANNELS}
    if (
        pending_account["submitted_pending_slots"] != [first]
        or pending_account["unsubmitted_slots"] != [second]
        or pending_account["offline_exercise"]["inflight_upper"] != config["offline_upper_bound"]
        or pending_account["offline_exercise"]["total_upper"] != limit
    ):
        raise ValueError("A pending submission did not reserve the registered bound")
    rejected = {
        "duplicate_backend_identity": _expect_rejected(
            lambda: open_actor.reserve_offline(offline, second, "synthetic-first"),
            "already registered",
        ),
        "terminal_identity_mismatch": _expect_rejected(
            lambda: open_actor.record_offline(
                offline, first, dispatch="wrong", source=FIXTURE_SOURCE
            ),
            "does not match the reserved actor submission",
        ),
    }
    measured = {"input": 4_000, "output": 2_200, "reasoning_output": 1_600, "cached_input": 1_500}
    open_actor.record_offline(
        offline, first, dispatch="synthetic-first", source=FIXTURE_SOURCE, usage=measured
    )
    open_actor.record_offline(
        offline, second, dispatch="synthetic-cancel", error="canceled after entry"
    )
    if cap == PROBES:
        rejected["third_probe"] = _expect_rejected(
            lambda: _register(offline, 3), "call budget is exhausted"
        )
    else:
        failure, unentered = [_register(offline, number) for number in (3, 4)]
        open_actor.record_offline(
            offline,
            failure,
            dispatch="synthetic-failed",
            error="failed after entry",
            usage={"input": 1_000, "output": 250, "reasoning_output": 125},
        )
        open_actor.record_offline(
            offline,
            unentered,
            dispatch="synthetic-no-entry",
            error="verified before entry",
            entered=False,
        )
        measured.update(input=5_000, output=2_450)
    result = open_actor.status(offline)
    exercise = result["offline_exercise"]
    expected = {channel: measured[channel] for channel in CHANNELS}
    if (
        result["submitted_pending_slots"]
        or result["real_submitted_slots"]
        or result["real_model_usage"] != dict.fromkeys(CHANNELS, 0)
        or exercise["measured"] != expected
        or exercise["terminal_unmetered_upper"] != config["offline_upper_bound"]
        or open_actor.source(offline / "actors" / first) != FIXTURE_SOURCE
    ):
        raise ValueError("The recovered terminal receipts did not reconcile to the planned charges")
    atomic_json(offline / "settled.json", result)
    return {
        "limits": cap,
        "rejections": rejected,
        "fixture_usage": exercise,
        "real_dispatch_held": True,
        "real_actor_entries": 0,
    }


def run(registration: Path, output: Path) -> dict:
    pilot = _read(registration)
    subledgers = pilot["actor_allocation"]
    if subledgers != {"probes": PROBES, "learning": LEARNING}:
        raise ValueError("Actor probe and learning limits differ from the registered design")
    total = {key: sum(journal[key] for journal in subledgers.values()) for key in PROBES}
    if any(
        total[key] != pilot["limits"][key] or total[key] > pilot["project_remaining_at_start"][key]
        for key in total
    ):
        raise ValueError(
            "The two actor subledgers must fit the frozen batch cap and inherited project balance"
        )
    actor = _read(open_actor.DEFAULT_CONFIG)
    output.mkdir(parents=True, exist_ok=False)
    host = audit(actor)
    host.update(permissions=_permissions(), protocol=_local_protocol())
    host["registered_route"] = {
        "backend": actor["backend"],
        "model": actor["model"],
        "reasoning_effort": actor["reasoning_effort"],
        "timeout_s": actor["timeout_s"],
        "application_payload_bytes": {
            "input": actor["max_input_bytes"],
            "output": actor["max_output_bytes"],
        },
    }
    host["contract"] = {
        "context_assembly": "Fresh isolated CLI working directory is available. User payload bytes omit assembled instructions, tool declarations and tool results. The CLI model context window is not a verified bound on aggregate billed input.",
        "output_and_reasoning": "The accepted output schema constrains answer shape. Terminal output usage can include reasoning, while the CLI does not expose an enforced bound covering it.",
        "entry_count_and_retries": "A CLI turn ID counts one turn, while the same turn can include additional model requests. The installed CLI refuses max-retry overrides for its built-in provider. No one-entry guarantee was established.",
        "tool_policy": "The CLI supports a read-only sandbox and selected tool-disable settings. Legacy code detects tool items after completion. An enforced tool-free route still needs verification before any probe.",
        "dispatch_and_recovery": "The installed schema exposes thread and turn IDs for start, interrupt, token usage updates and terminal events, plus thread read. The experimental thread sample has a response ID and optional usage, but inherits an existing turn and exposes no billable bounds. Existing receipt accounting deduplicates native identity, checks prompt binding, and keeps unresolved submissions reserved. Timeout or interruption does not prove provider non-entry or total usage.",
        "unresolved_entry_upper": None,
    }
    atomic_json(output / "capability.json", host)
    journals = {label: _fixture(output / label, actor, caps) for label, caps in subledgers.items()}
    report = {
        "status": "held_backend_bound_unavailable",
        "pilot_registration": str(registration),
        "admission_audit": "capability.json",
        "real_submissions": 0,
        "real_actor_entries": 0,
        "real_model_usage": {"input": 0, "output": 0},
        "held_experiment_budget": total,
        "journals": journals,
        "purpose": "Verify host capability and permission, then exercise the two actor journals through the registered dispatcher and receipt accountant without model traffic.",
        "result": "The configured ChatGPT Codex route remains held. The offline journals preserve a pending submission, recover only its matching receipt, preserve actual usage for measured failures, charge both synthetic bounds on unknown cancellation usage, and reject a third probe.",
        "conclusion": "Known terminal usage and local cancellation are available mechanisms. This audit found no approved route with enforceable bounds on all billed input and reasoning-inclusive output or a guaranteed one-entry retry policy. Neither the 2 probe entries nor the 36 learning entries were submitted.",
    }
    atomic_json(output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.pilot_registration, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
