"""Read wall-clock stages and jaw motion from original retainer worker traces."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path

from geoevo import native_successor
from geoevo.m3_supplement import read


def _lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def _timestamp(timestamp):
    return datetime.fromisoformat(timestamp.replace("Z", "+00:00"))


def _step(event):
    return round(event["simulator_time_s"] * 20)


def _open_interval(samples, first, last, *, phase, completed, placement):
    rows = [sample for sample in samples if first <= sample["step_index"] <= last]
    opened = next((sample["step_index"] for sample in rows
                   if sample["robot_state"]["gripper_positions"]["primary"] >= .95), None)
    return {"phase": phase, "first_action_step": first, "last_recorded_step": last,
            "observed_command_steps": len(rows), "command_returned": completed,
            "first_measured_open_step": opened, "steps_to_measured_open": opened - first + 1 if opened else None,
            "native_placement_step": placement if placement is not None and first <= placement <= last else None}


def _openings(run, samples, starts, ends, placement):
    result = run / "source/program-result.json"
    if result.is_file():
        measured = (read(result).get("result") or {}).get("policy_diagnostics", {}).get("gripper_openings", [])
        if measured:
            return [_open_interval(samples, item["first_action_step"], item["end_step"], phase=item["phase"],
                                   completed=True, placement=placement) for item in measured]

    rows = []
    for start in starts:
        if start["name"] != "open_gripper":
            continue
        end = ends.get(start["span_id"])
        last = _step(end) if end is not None else samples[-1]["step_index"]
        # The trace can contain a regrasp. Keep ordinal identity unless native placement
        # independently identifies the release, or this is the interrupted command.
        phase = "open_gripper"
        if placement is not None and _step(start) < placement <= last:
            phase = "place_release"
        elif end is None:
            phase = "interrupted_open_gripper"
        rows.append(_open_interval(samples, _step(start) + 1, last, phase=phase,
                                   completed=end is not None, placement=placement))
    return rows


def _activity(run, start):
    tool = start["name"]
    if tool == "move_to_joints":
        index = start["span_id"].removeprefix("span-")
        call = run / "trace/calls" / f"call-{index}-move-to-joints/input.json"
        single_tick = call.is_file() and read(call)["kwargs"].get("max_steps") == 1
        return "single_tick_joint_holds" if single_tick else "joint_motion"
    if tool in ("get_observation", "get_task_context"):
        return "public_observation"
    if tool in ("open_gripper", "close_gripper", "set_grippers"):
        return "gripper_motion_and_wait"
    return "other"


def _add_interval(totals, name, start, end):
    entry = totals[name]
    entry["completed_calls"] += 1
    entry["seconds"] += end["duration_s"]
    entry["control_steps"] += _step(end) - _step(start)


def _round_intervals(totals):
    return {name: {**item, "seconds": round(item["seconds"], 6)} for name, item in totals.items()}


def trace_timing(row):
    """Use original step and span identities without inferring an unseen native terminal."""
    archive = row.get("run")
    if archive is None:
        return None
    run = Path(archive)
    path = run / "trace/events.jsonl"
    step_path = run / "episode/steps.jsonl"
    if not path.is_file() or not step_path.is_file():
        return None
    events, samples = _lines(path), _lines(step_path)
    if not events or not samples:
        return None
    step_count = samples[-1]["step_index"]
    if step_count != row["steps"]:
        raise ValueError(f"Worker trace and receipt disagree on final step: {row['run_id']}")
    program_events = [event for event in events if event["category"] == "program"]
    if not program_events:
        return None
    starts = [event for event in program_events if event["event"] == "span_start"]
    ends = {event["span_id"]: event for event in program_events if event["event"] == "span_end"}
    first_time = _timestamp(program_events[0]["timestamp"])
    totals = defaultdict(lambda: {"completed_calls": 0, "seconds": 0.0, "control_steps": 0})
    activities = defaultdict(lambda: {"completed_calls": 0, "seconds": 0.0, "control_steps": 0})
    last_open_span = None
    for start in starts:
        end = ends.get(start["span_id"])
        if end is None:
            last_open_span = {"tool": start["name"], "before_action_step": _step(start),
                              "after_program_start_s": round(
                                  (_timestamp(start["timestamp"]) - first_time).total_seconds(), 6),
                              "recorded_control_steps": step_count - _step(start)}
            continue
        _add_interval(totals, start["name"], start, end)
        _add_interval(activities, _activity(run, start), start, end)

    trace_seconds = (_timestamp(program_events[-1]["timestamp"]) - first_time).total_seconds()
    accounted = sum(item["seconds"] for item in totals.values())
    deadline = row["assignment"]["timeout_s"]
    timed_out = row["termination"] == "wall_timeout"
    raw = row["wall_s"]
    score = row.get("native_score") or {}
    attempted = _openings(run, samples, starts, ends, score.get("place_step"))
    outcome = run / "outcome.json"
    recorder = run / "run.json"
    started = read(recorder).get("started_at") if recorder.is_file() else None
    before_program = (first_time - _timestamp(started)).total_seconds() if started else None
    return {
        "worker_limit_s": deadline, "receipt_wall_s": raw,
        "worker_seconds": min(raw, deadline) if timed_out else raw,
        "supervisor_tail_s": round(max(0, raw - deadline), 6) if timed_out else 0,
        "elapsed_trace_prefix_s": round(trace_seconds, 6),
        "run_start_to_first_program_span_s": round(before_program, 6) if before_program is not None else None,
        "between_spans_s": round(trace_seconds - accounted, 6),
        "completed_calls": _round_intervals(totals), "activities": _round_intervals(activities),
        "worker_recorded_timing": read(outcome).get("timing") if outcome.is_file() else None,
        "incomplete_call": last_open_span, "last_recorded_step": step_count,
        "open_gripper_intervals": attempted, "scored_place_step": score.get("place_step"),
        "scored_final_clear": score.get("final_clear"), "wall_timeout": timed_out,
    }


def review(archives):
    result = []
    for archive in archives:
        config = read(archive / "registration.json")
        rows = native_successor.closed_rows(archive, config["partition"])
        result.append({"registration_id": config["id"], "archive": str(archive.resolve()),
                       "workers": config.get("workers", 1), "renderer_threads": config.get("renderer_threads", 2),
                       "rows": [{"slot": row["assignment"]["slot"], "run_id": row.get("run_id"),
                                 "receipt": row.get("receipt"), "disposition": row["disposition"],
                                 "timing": trace_timing(row)} for row in rows]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    print(json.dumps(review(parser.parse_args().archives), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
