"""Dispatch and account for bounded, public-input ASPIRE actor calls."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import tempfile
import time

DEFAULT_CONFIG = Path("configs/geoevo/batch2-actor.json")
SCHEMA = {
    "type": "object",
    "properties": {"source": {"type": "string"}},
    "required": ["source"],
    "additionalProperties": False,
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, content: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _paths(root: Path, count: int) -> list[Path]:
    return [root / f"call-{index:02d}" for index in range(1, count + 1)]


def prepare(root: Path, config: dict, prompts: list[Path]) -> list[Path]:
    """Register all prompts and limits before dispatch."""
    limits = ("timeout_s", "max_calls", "max_input_bytes", "max_output_bytes")
    if any(type(config[key]) is not int or config[key] <= 0 for key in limits):
        raise ValueError("Actor limits must be positive integers")
    if not config["model"] or not config["reasoning_effort"]:
        raise ValueError("Actor model and reasoning effort must be set")
    if not 0 < len(prompts) <= config["max_calls"]:
        raise ValueError("Prompt count exceeds the registered call limit or is zero")
    public_prompts = [path.read_bytes() for path in prompts]
    for prompt in public_prompts:
        if not prompt.decode("utf-8").strip() or len(prompt) > config["max_input_bytes"]:
            raise ValueError("Each public prompt must be nonempty UTF-8 within the input cap")
    root.mkdir(parents=True)
    calls = _paths(root, len(prompts))
    _write(root / "registration.json", {"config": config, "calls": [path.name for path in calls]})
    for path, prompt in zip(calls, public_prompts, strict=True):
        path.mkdir()
        (path / "prompt.txt").write_bytes(prompt)
        _write(path / "response-schema.json", SCHEMA)
    return calls


def _receipt(path: Path, config: dict, backend: str) -> dict:
    return {
        "role": "ASPIRE actor",
        "backend": backend,
        "requested_calls": 1,
        "entered_calls": 0,
        "completed_calls": 0,
        "model": config["model"],
        "reasoning_effort": config["reasoning_effort"],
        "timeout_s": config["timeout_s"],
        "input_bytes": (path / "prompt.txt").stat().st_size,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "usage": None,
        "error": None,
    }


def _finish(path: Path, receipt: dict, config: dict) -> dict:
    response = path / "response.json"
    receipt["raw_response"] = response.name if response.is_file() else None
    if receipt["error"] is None:
        try:
            raw = response.read_bytes()
            receipt["response_bytes"] = len(raw)
            if len(raw) > config["max_output_bytes"]:
                raise ValueError("Response exceeds the registered output cap")
            body = json.loads(raw)
            if (
                not isinstance(body, dict)
                or set(body) != {"source"}
                or not isinstance(body["source"], str)
                or not body["source"].strip()
            ):
                raise ValueError("Actor response must contain one nonempty source string")
        except (OSError, ValueError) as exc:
            receipt["error"] = str(exc)
    receipt["status"] = "completed" if receipt["error"] is None else "failed"
    _write(path / "receipt.json", receipt)
    return receipt


def _events(path: Path, receipt: dict) -> None:
    """Count turn events and retain the provider's actual usage reported by the CLI."""
    with (path / "events.jsonl").open(encoding="utf-8", errors="replace") as events:
        for line in events:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("type")
            if kind == "thread.started":
                receipt["dispatch"] = event["thread_id"]
            elif kind == "turn.started":
                receipt["entered_calls"] += 1
            elif kind == "turn.completed":
                receipt["completed_calls"] += 1
                receipt["usage"] = event.get("usage")
            elif kind == "turn.failed":
                receipt["turn_error"] = event.get("error")


def dispatch(path: Path, config: dict) -> dict:
    """Run one isolated turn through the configured Codex CLI backend."""
    receipt = _receipt(path, config, "codex exec")
    started = time.monotonic()
    with (
        tempfile.TemporaryDirectory(prefix="geoevo-batch-actor-") as isolated,
        (path / "events.jsonl").open("wb") as events,
        (path / "stderr.txt").open("wb") as stderr,
    ):
        work = Path(isolated)
        command = [
            "codex",
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--json",
            "--model",
            config["model"],
            "-c",
            f"model_reasoning_effort={json.dumps(config['reasoning_effort'])}",
            "-c",
            f"log_dir={json.dumps(str(work / 'logs'))}",
            "-c",
            f"sqlite_home={json.dumps(str(work / 'sqlite'))}",
            "--output-schema",
            str(path / "response-schema.json"),
            "--output-last-message",
            str(path / "response.json"),
            "-",
        ]
        try:
            result = subprocess.run(
                command,
                input=(path / "prompt.txt").read_bytes(),
                cwd=work,
                stdout=events,
                stderr=stderr,
                timeout=config["timeout_s"],
                check=False,
            )
            receipt["exit_code"] = result.returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            receipt.update(error=str(exc), exit_code=None)
    receipt["wall_s"] = round(time.monotonic() - started, 6)
    _events(path, receipt)
    if receipt["error"] is None:
        if receipt["exit_code"] != 0:
            receipt["error"] = f"Codex exec exited with code {receipt['exit_code']}"
        elif (receipt["entered_calls"], receipt["completed_calls"]) != (1, 1):
            receipt["error"] = "Codex exec did not report one entered and completed turn"
    if receipt["error"] and not receipt["entered_calls"]:
        stderr = (path / "stderr.txt").read_text(encoding="utf-8", errors="replace")
        if "failed to initialize in-process app-server client" in stderr:
            receipt["failure_stage"] = "app_server_startup"
        else:
            receipt["failure_stage"] = "before_turn_start"
    if receipt["error"] and receipt["entered_calls"]:
        receipt["failure_stage"] = "after_turn_start"
    return _finish(path, receipt, config)


def intake(path: Path, config: dict, origin_path: Path, response: Path | None) -> dict:
    """Record an isolated Codex delegate's terminal evidence using the same packet."""
    if (path / "receipt.json").exists():
        raise ValueError("The registered call already has a terminal receipt")
    origin = _read(origin_path)
    if (
        origin["backend"] != "Codex agent"
        or origin["model"] != config["model"]
        or origin["reasoning_effort"] != config["reasoning_effort"]
        or origin["entered_calls"] not in (0, 1)
        or not 0 <= origin["completed_calls"] <= origin["entered_calls"]
        or not origin["dispatch"]
        or not 0 <= origin["wall_s"] < float("inf")
    ):
        raise ValueError("The native dispatch receipt must identify the registered model and turn")
    if response is not None:
        (path / "response.json").write_bytes(response.read_bytes())
    (path / "origin.json").write_bytes(origin_path.read_bytes())
    receipt = _receipt(path, config, origin["backend"])
    for key in (
        "dispatch",
        "started_at_utc",
        "entered_calls",
        "completed_calls",
        "wall_s",
        "usage",
        "error",
    ):
        receipt[key] = origin[key]
    if receipt["error"] is None:
        if receipt["wall_s"] > config["timeout_s"]:
            receipt["error"] = "The native call exceeded its registered wall limit"
        elif receipt["completed_calls"] != 1:
            receipt["error"] = "The native actor did not report a completed turn"
    return _finish(path, receipt, config)


def summarize(root: Path, calls: list[Path]) -> dict:
    """Summarize completed dispatch receipts, including missing usage."""
    rows = [_read(path / "receipt.json") for path in calls if (path / "receipt.json").is_file()]
    summary = {
        "planned_calls": len(calls),
        "recorded_calls": len(rows),
        "entered_calls": sum(row["entered_calls"] for row in rows),
        "completed_calls": sum(row["completed_calls"] for row in rows),
        "valid_responses": sum(row["status"] == "completed" for row in rows),
        "calls_with_usage": sum(row["usage"] is not None for row in rows),
        "fully_metered": len(rows) == len(calls) and all(row["usage"] is not None for row in rows),
        "actor_wall_s": round(sum(row["wall_s"] for row in rows), 6),
        "receipts": [
            f"{path.name}/receipt.json" for path in calls if (path / "receipt.json").is_file()
        ],
    }
    _write(root / "summary.json", summary)
    return summary


def main() -> int:
    """Run a batch or write its public-input packet for isolated dispatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for command in ("run", "prepare"):
        staged = commands.add_parser(command)
        staged.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        staged.add_argument("--prompt", type=Path, action="append", required=True)
        staged.add_argument("--output-root", type=Path, required=True)
    native = commands.add_parser("intake")
    native.add_argument("--output-root", type=Path, required=True)
    native.add_argument("--call", required=True)
    native.add_argument("--origin", type=Path, required=True)
    native.add_argument("--response", type=Path)
    args = parser.parse_args()
    root = args.output_root.resolve()
    if args.stage == "intake":
        registration = _read(root / "registration.json")
        if args.call not in registration["calls"]:
            native.error("Choose a call from the registered batch")
        result = intake(root / args.call, registration["config"], args.origin, args.response)
        summarize(root, [root / call for call in registration["calls"]])
        return 0 if result["status"] == "completed" else 1
    config = _read(args.config)
    calls = prepare(root, config, args.prompt)
    if args.stage == "prepare":
        return 0
    for path in calls:
        dispatch(path, config)
        summary = summarize(root, calls)
    return 0 if summary["valid_responses"] == len(calls) else 1


if __name__ == "__main__":
    raise SystemExit(main())
