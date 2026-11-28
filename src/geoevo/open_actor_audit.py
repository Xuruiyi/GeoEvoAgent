"""Inspect the installed Codex actor's contract without starting a model turn."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile

from cap_harness.artifacts import atomic_json
from geoevo.open_actor import DEFAULT_CONFIG, LIVE_BLOCKER

OUTPUT_LIMIT_FIELDS = (
    "max_output_tokens",
    "model_max_output_tokens",
    "max_completion_tokens",
    "model_max_completion_tokens",
    "max_new_tokens",
    "model_reasoning_token_budget",
)


def _codex(work: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["codex", *arguments],
        cwd=work,
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )


def audit(config: dict) -> dict:
    """Read the local schemas, registered CLI settings, and model catalog metadata."""
    with tempfile.TemporaryDirectory(prefix="geoevo-actor-contract-") as temp:
        work = Path(temp)
        version_result = _codex(work, "--version")
        version = version_result.stdout.strip() if version_result.returncode == 0 else None
        login = _codex(work, "login", "status")
        login_text = f"{login.stdout}\n{login.stderr}".lower()
        login_type = (
            "ChatGPT"
            if login.returncode == 0 and "logged in using chatgpt" in login_text
            else "API key"
            if login.returncode == 0 and "logged in using an api key" in login_text
            else "unknown"
        )
        startup_config = {}
        for field in (*OUTPUT_LIMIT_FIELDS, "model_context_window"):
            probe = _codex(
                work,
                "app-server",
                "--print-startup-config",
                "--strict-config",
                "-c",
                f"{field}=10000",
            )
            startup_config[field] = (
                "accepted"
                if probe.returncode == 0
                else "unknown configuration field"
                if "unknown configuration field" in probe.stdout
                else "configuration error"
            )
        generated = _codex(work, "app-server", "generate-json-schema", "--out", str(work))
        properties = {}
        if generated.returncode == 0:
            for schema_name in (
                "ThreadStartParams",
                "TurnStartParams",
                "ThreadTokenUsageUpdatedNotification",
                "ConfigReadResponse",
            ):
                schema = json.loads(
                    (work / "v2" / f"{schema_name}.json").read_text(encoding="utf-8")
                )
                node = (
                    schema["definitions"]["Config"]
                    if schema_name == "ConfigReadResponse"
                    else schema
                )
                properties[schema_name] = sorted(node["properties"])
    home = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
    model_metadata = {}
    cache = home / "models_cache.json"
    if cache.is_file():
        for model in json.loads(cache.read_text(encoding="utf-8"))["models"]:
            if model.get("slug") == config["model"]:
                model_metadata = {
                    key: model.get(key)
                    for key in (
                        "slug",
                        "supported_in_api",
                        "context_window",
                        "max_context_window",
                    )
                }
                model_metadata["catalog_declares_output_limit"] = any(
                    field in model for field in OUTPUT_LIMIT_FIELDS
                )
                model_metadata["requested_effort_supported"] = any(
                    row["effort"] == config["reasoning_effort"]
                    for row in model.get("supported_reasoning_levels", [])
                )
                break
    # Presence only. The audit never opens auth.json or prints credential values.
    direct_credential = any(
        os.environ.get(name) for name in ("OPENAI_API_KEY", "AZURE_OPENAI_API_KEY")
    )
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "conclusion": LIVE_BLOCKER,
        "cli_version": version,
        "registered_cli_version": config["cli_version"],
        "login_type": login_type,
        "direct_api_env_configured": direct_credential,
        "model_metadata": model_metadata,
        # Field names include 'token'; preserve them as data, not redacted dict keys.
        "strict_startup_config_probes": [
            {"setting": key, "result": value} for key, value in startup_config.items()
        ],
        "app_server_schema_generated": generated.returncode == 0,
        "app_server_schema_properties": [
            {"schema": name, "fields": fields} for name, fields in properties.items()
        ],
        "enforceable_billable_upper": None,
        "real_actor_entries": 0,
        "real_model_usage": {"input": 0, "output": 0},
        "held_live_budget": {
            "calls": config["max_calls"],
            "input": config["max_model_input"],
            "output": config["max_model_output"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    atomic_json(args.output, audit(config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
