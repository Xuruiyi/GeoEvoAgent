"""Register, dispatch, or receive exactly one public-input ASPIRE turn per M3 slot."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import tempfile

from cap_harness.artifacts import atomic_json
from geoevo import actor_batch

BACKENDS = {"codex exec", "Codex agent"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def _lock(root: Path) -> Iterator[None]:
    with (root / ".actors.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _config(root: Path) -> dict:
    return read_json(root / "registration.json")["actor"]


def validate_config(config: dict, slots: int) -> None:
    if config.get("backend") not in BACKENDS:
        raise ValueError("Choose one backend for all actor slots")
    if any(
        type(config.get(key)) is not int or config[key] <= 0
        for key in ("max_calls", "max_input_bytes", "max_output_bytes", "timeout_s")
    ):
        raise ValueError("Actor limits must be positive integers")
    if not all(config.get(key) for key in ("model", "reasoning_effort")):
        raise ValueError("Actor model and reasoning effort must be registered")
    if slots > config["max_calls"]:
        raise ValueError("The registered design exceeds the actor call budget")


def _paths(root: Path) -> list[Path]:
    return sorted(path for path in (root / "actors").glob("*") if (path / "slot.json").is_file())


def _slot(root: Path, slot: str) -> Path:
    if not slot or not slot.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Use a registered actor slot ID")
    path = root / "actors" / slot
    if not (path / "slot.json").is_file():
        raise ValueError(f"Actor slot has no registered prompt: {slot}")
    return path


def register(root: Path, slot: str, prompt: str, *, block: str, arm: str, kind: str) -> Path:
    config = _config(root)
    data = prompt.encode("utf-8")
    if not prompt.strip() or len(data) > config["max_input_bytes"]:
        raise ValueError(f"Prompt for {slot} exceeds its registered input budget or is empty")
    parent = root / "actors"
    parent.mkdir(exist_ok=True)
    path = parent / slot
    binding = {"slot": slot, "block": block, "arm": arm, "kind": kind, "actor": config}
    with _lock(root):
        if path.is_dir():
            if (
                read_json(path / "slot.json") != binding
                or (path / "prompt.txt").read_bytes() != data
            ):
                raise ValueError(f"The effective prompt or assignment changed for {slot}")
            return path
        if len(_paths(root)) >= config["max_calls"]:
            raise ValueError("The actor call budget is exhausted")
        with tempfile.TemporaryDirectory(prefix=".registration-", dir=parent) as workspace:
            pending = Path(workspace) / slot
            pending.mkdir()
            (pending / "prompt.txt").write_bytes(data)
            atomic_json(pending / "response-schema.json", actor_batch.SCHEMA)
            atomic_json(pending / "slot.json", binding)
            pending.rename(path)
    return path


def _reserve(root: Path, path: Path, backend: str, submission: str) -> dict:
    config = _config(root)
    if config["backend"] != backend:
        raise ValueError("All actor slots must use the registered backend")
    if not submission.strip():
        raise ValueError("An actor submission requires a unique ID")
    if (path / "dispatch.json").exists() or (path / "receipt.json").exists():
        raise ValueError(f"Actor slot already submitted or received: {path.name}")
    for sibling in _paths(root):
        start = sibling / "dispatch.json"
        if start.is_file() and read_json(start)["submission"] == submission:
            raise ValueError(
                f"Actor submission {submission} is already registered at {sibling.name}"
            )
    (path / "submitted-prompt.txt").write_bytes((path / "prompt.txt").read_bytes())
    marker = {
        "slot": path.name,
        "backend": backend,
        "submission": submission,
        "prompt": "submitted-prompt.txt",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(path / "dispatch.json", marker)
    return marker


def reserve(root: Path, slot: str, submission: str) -> dict:
    with _lock(root):
        return _reserve(root, _slot(root, slot), "Codex agent", submission)


def _bound_prompt(path: Path, effective: bytes) -> None:
    if (path / "submitted-prompt.txt").read_bytes() != effective or (
        path / "prompt.txt"
    ).read_bytes() != effective:
        raise ValueError(f"Submitted prompt differs from effective registered prompt: {path.name}")


def dispatch(root: Path, slot: str) -> dict:
    path = _slot(root, slot).resolve()
    with _lock(root):
        _reserve(root, path, "codex exec", slot)
    try:
        version = subprocess.run(
            ["codex", "--version"], capture_output=True, text=True, check=False, timeout=15
        )
        details = {
            "version": version.stdout.strip() if not version.returncode else None,
            "stderr": version.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        details = {"version": None, "error": str(exc)}
    atomic_json(path / "cli.json", details)
    receipt = actor_batch.dispatch(path, _config(root))
    tools = _tool_items(path)
    audit = {"valid": not tools and details["version"] is not None, "tool_items": tools}
    atomic_json(path / "isolation.json", audit)
    return {**receipt, "isolation": audit}


def _tool_items(path: Path) -> list[dict]:
    items = {}
    with (path / "events.jsonl").open(encoding="utf-8", errors="replace") as events:
        for line in events:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") not in {"reasoning", "agent_message"}:
                items[item.get("id")] = {"id": item.get("id"), "type": item.get("type")}
    return list(items.values())


def intake(
    root: Path, slot: str, prompt: Path, origin_path: Path, response_path: Path | None
) -> dict:
    path = _slot(root, slot)
    origin = read_json(origin_path)
    with _lock(root):
        start = read_json(path / "dispatch.json")
        if start["backend"] != "Codex agent" or _config(root)["backend"] != "Codex agent":
            raise ValueError("This actor slot does not accept a native Codex agent receipt")
        if origin.get("slot") != slot or origin.get("dispatch") != start["submission"]:
            raise ValueError("Native origin must identify the reserved slot and dispatch")
        _bound_prompt(path, prompt.read_bytes())
        return actor_batch.intake(path, _config(root), origin_path, response_path)


def source(path: Path) -> str | None:
    """Read the bound source only after the single registered turn has a valid receipt."""
    receipt = path / "receipt.json"
    if not receipt.is_file():
        raise ValueError(f"Actor slot has no terminal receipt: {path.name}")
    _bound_prompt(path, (path / "prompt.txt").read_bytes())
    receipt = read_json(receipt)
    start = read_json(path / "dispatch.json")
    if receipt["backend"] != start["backend"]:
        raise ValueError(f"Actor receipt backend differs from the registered dispatch: {path.name}")
    if receipt["backend"] == "Codex agent" and receipt["dispatch"] != start["submission"]:
        raise ValueError(f"Native receipt does not match its reserved submission: {path.name}")
    if receipt["backend"] == "codex exec" and (
        not read_json(path / "cli.json")["version"] or _tool_items(path)
    ):
        return None
    if receipt["status"] == "completed":
        submission = receipt.get("dispatch")
        others = [
            read_json(other / "receipt.json").get("dispatch")
            for other in _paths(path.parent.parent)
            if other != path and (other / "receipt.json").is_file()
        ]
        if not submission or submission in others:
            raise ValueError(f"Actor terminal dispatch must be present and unique: {path.name}")
    return read_json(path / "response.json")["source"] if receipt["status"] == "completed" else None


def status(root: Path) -> dict:
    rows = []
    for path in _paths(root):
        row = read_json(path / "slot.json")
        row["state"] = "ready"
        if (path / "dispatch.json").is_file():
            row["state"] = "submitted"
            row["dispatch"] = read_json(path / "dispatch.json")
        if (path / "receipt.json").is_file():
            row["receipt"] = read_json(path / "receipt.json")
            row["state"] = row["receipt"]["status"]
            if (path / "isolation.json").is_file():
                row["isolation"] = read_json(path / "isolation.json")
                if not row["isolation"]["valid"]:
                    row["state"] = "isolation_failed"
        rows.append(row)
    receipts = [row["receipt"] for row in rows if "receipt" in row]
    return {
        "slots": rows,
        "registered_slots": len(rows),
        "submitted_slots": sum("dispatch" in row for row in rows),
        "entered_calls": sum(row["entered_calls"] for row in receipts),
        "completed_calls": sum(row["completed_calls"] for row in receipts),
        "metered_calls": sum(row["usage"] is not None for row in receipts),
    }


def dispatch_ready(root: Path, workers: int, blocks: list[str] | None = None) -> dict:
    if workers < 1:
        raise ValueError("At least one actor worker is required")
    selected = [
        row["slot"]
        for row in status(root)["slots"]
        if row["state"] == "ready" and (not blocks or row["block"] in blocks)
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = {slot: pool.submit(dispatch, root, slot) for slot in selected}
    return {
        "dispatches": {slot: future.result() for slot, future in results.items()},
        "accounting": status(root),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    ready = commands.add_parser("dispatch-ready")
    ready.add_argument("--workers", type=int, default=1)
    ready.add_argument("--block", action="append")
    for command in ("dispatch", "reserve", "intake"):
        actor = commands.add_parser(command)
        actor.add_argument("--slot", required=True)
        if command == "reserve":
            actor.add_argument("--submission", required=True)
        elif command == "intake":
            actor.add_argument("--prompt", type=Path, required=True)
            actor.add_argument("--origin", type=Path, required=True)
            actor.add_argument("--response", type=Path)
    args = parser.parse_args()
    root = args.output_root.resolve()
    if args.command == "status":
        result = status(root)
    elif args.command == "dispatch-ready":
        result = dispatch_ready(root, args.workers, args.block)
    elif args.command == "dispatch":
        result = dispatch(root, args.slot)
    elif args.command == "reserve":
        result = reserve(root, args.slot, args.submission)
    else:
        result = intake(root, args.slot, args.prompt, args.origin, args.response)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(result.get("status") == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
