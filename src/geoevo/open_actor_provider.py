"""A local bridge for a provider that enforces an aggregate billing contract."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

BOUNDED = "bounded provider"
FIXTURE = "offline provider fixture"
CHANNELS = ("calls", "input", "output")
STUDY_SUBMISSION_LIMITS = {"calls": 1, "input": 50_000, "output": 10_000}
VALIDATION_SUBMISSION_LIMITS = {"calls": 1, "input": 4_000, "output": 1_024}
VALIDATION_LIMITS = {key: 2 * value for key, value in VALIDATION_SUBMISSION_LIMITS.items()}
REQUIRED_CAPABILITIES = (
    "aggregate_billed_input",
    "aggregate_reasoning_inclusive_output",
    "all_entries_including_retries",
    "bounds_apply_through_disconnect",
    "terminal_lookup_by_submission",
    "idempotent_submission",
    "tool_free_public_prompt",
)


class TransportError(RuntimeError):
    """The bridge could not establish a provider result."""


class BeforeSubmit(TransportError):
    """The bridge process was never started for this operation."""


def contract(config: dict) -> dict:
    provider = config["provider"]
    return {
        "protocol": 1,
        "identity": provider["identity"],
        "model": config["model"],
        "reasoning_effort": config["reasoning_effort"],
        "bounds": provider["bounds"],
    }


def validate(config: dict) -> None:
    provider = config.get("provider")
    if (
        not isinstance(provider, dict)
        or not isinstance(provider.get("identity"), str)
        or not provider["identity"].strip()
    ):
        raise ValueError("Register the provider account and deployment identity")
    bounds = provider.get("bounds")
    if (
        not isinstance(bounds, dict)
        or set(bounds) != set(CHANNELS)
        or any(type(value) is not int or value <= 0 for value in bounds.values())
    ):
        raise ValueError("Register positive provider-enforced call, input and output bounds")
    if config["backend"] == BOUNDED:
        command = provider.get("command")
        if (
            not isinstance(command, list)
            or not command
            or any(not isinstance(part, str) or not part for part in command)
            or not Path(command[0]).is_absolute()
        ):
            raise ValueError("Register the authorized bridge executable by absolute path")


def study_bounds(config: dict, slots: int, allocation: dict) -> bool:
    """Check both per-submission bounds and aggregate space for all planned slots."""
    if config["backend"] != BOUNDED:
        return False
    bounds = config["provider"]["bounds"]
    return bounds["calls"] == 1 and all(
        bounds[key] <= limit and slots * bounds[key] <= allocation[key]
        for key, limit in STUDY_SUBMISSION_LIMITS.items()
    )


def request(config: dict, operation: str, *, disconnect_before_reply=False, **payload) -> dict:
    """The gateway receives public data only and owns provider-native credentials."""
    if disconnect_before_reply and operation != "submit":
        raise ValueError("Only a validation submission may disconnect before its reply")
    message = {"operation": operation, **contract(config), **payload}
    data = json.dumps(message).encode()
    try:
        process = subprocess.Popen(
            config["provider"]["command"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        raise BeforeSubmit("Provider bridge could not start") from exc
    with process:
        if disconnect_before_reply:
            # Remove the terminal reply channel without changing the submitted packet.
            process.stdout.close()
            process.stdout = None
        try:
            stdout, _ = process.communicate(data, timeout=config["timeout_s"])
        except (OSError, subprocess.TimeoutExpired) as exc:
            process.kill()
            raise TransportError("Provider bridge disconnected after launch") from exc
    if disconnect_before_reply:
        raise TransportError("Validation disconnected the provider reply channel before terminal delivery")
    if process.returncode:
        raise TransportError(f"Provider bridge exited with code {process.returncode}")
    try:
        result = json.loads(stdout)
    except (ValueError, UnicodeError) as exc:
        raise TransportError("Provider bridge returned an invalid response") from exc
    if not isinstance(result, dict):
        raise TransportError("Provider bridge must return a JSON object")
    return result


def detect(config: dict, send) -> dict:
    """Check a read-only gateway reply before the first reservation; this never submits."""
    expected = contract(config)
    result = send(config, "capabilities")
    missing = [key for key in REQUIRED_CAPABILITIES if result.get(key) is not True]
    mismatched = [key for key, value in expected.items() if result.get(key) != value]
    return {
        "admitted": not (missing or mismatched),
        "missing_enforcement": missing,
        "mismatched_contract": mismatched,
        "registered_contract": expected,
    }
