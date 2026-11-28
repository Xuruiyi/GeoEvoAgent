"""Summarize the registered M3 admission pilot from its original receipts."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from cap_harness.artifacts import atomic_json
from geoevo.evaluation import trustworthy
from geoevo.m3_compare import STAGES

ARMS = ("A", "B", "C")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def receipts(root: Path) -> list[tuple[Path, dict]]:
    return [(path, read(path)) for path in sorted(root.rglob("receipt.json"))]


def constrained(row: dict) -> bool:
    return bool(row.get("constraints")) or (
        row.get("termination_reason") in {"step_limit", "wall_timeout"}
        or row.get("status") == "wall_timeout"
    )


def verified_rollout(path: Path, row: dict, *, allow_unavailable: bool = False) -> bool:
    """Bind a slot to its request and the original simulator outcome."""
    try:
        assignment = read(path.with_name("request.json"))
        if not assignment or not all(row.get(key) == value for key, value in assignment.items()):
            return False
        if row["status"] == "actor_candidate_unavailable":
            return (
                allow_unavailable
                and row["task_success"] is False
                and not row.get("run_id")
                and not row.get("run_dir")
                and row.get("steps_executed") is None
            )
        if not trustworthy(row):
            return False
        relative = Path(row["slot"], f"{row['seed']:04d}", row["run_id"])
        if str(relative) != row["run_dir"] or relative.is_absolute() or ".." in relative.parts:
            return False
        run_dir = path.parent.parent / relative
        identity, outcome, pair = (
            read(run_dir / name) for name in ("run.json", "outcome.json", "pair.json")
        )
        host = pair["host_evaluation"]
        contract_success = True
        docking_v1 = (row.get("worker_module"), assignment.get("version")) == (
            "geoevo.eccentric_directional", "eccentric-docking-v1",
        )
        if docking_v1 and "workorder_execution" not in pair:
            # The first docking face emitted the independent host score directly.
            score = host["score"]
            contract_success = score["success"]
            if (score["scoring_version"] != "eccentric-docking-host-v1"
                    or assignment["workorder"] != pair["public_task_context"]["metadata"]["public_workorder"]
                    or contract_success is not host["endpoint_success"]):
                return False
        elif "workorder" in assignment:
            execution = pair["workorder_execution"]
            contract_success = host["workorder_contract_success"]
            gate, terminal = execution["handoff"], execution["terminal"]
            expected = terminal["success"] is True and (
                not terminal["successor_required"] or (gate is not None and gate["status"] == "completed")
            )
            if (contract_success is not expected or execution != row.get("workorder_execution")
                    or execution["run_id"] != row["run_id"] or execution["case_id"] != row["case_id"]
                    or terminal["completed_success"] is not row["task_success"]):
                return False
        return (
            row["run_id"] == identity["run_id"] == pair["run_id"]
            and row["seed"] == identity["seed"] == pair["seed"]
            and row["case_id"] == path.parent.name == pair["case_id"]
            and pair["planned"] == assignment
            and all(
                row[key] == outcome[key]
                for key in (
                    "program_ok",
                    "task_success",
                    "steps_executed",
                    "simulator_duration_s",
                    "termination_reason",
                    "finalization_errors",
                )
            )
            and all(
                row[key] == pair[key]
                for key in (
                    "actual_q",
                    "actual_u",
                    "q_started",
                    "u_started",
                    "constraints",
                    "failure_reason",
                    "failed_phase",
                    "environment_closed",
                    "tool_calls",
                )
            )
            and row["task_success"]
            == (
                host["endpoint_success"]
                and contract_success
                and outcome["program_ok"]
                and not pair["constraints"]
            )
            and path.with_name("program.py").read_bytes()
            == (run_dir / "source/program.py").read_bytes()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def rollout_cost(rows: list[dict]) -> dict:
    return {
        "receipts": len(rows),
        "started_simulator_runs": sum(bool(row.get("run_id")) for row in rows),
        "completed_successes": sum(row.get("task_success") is True for row in rows),
        "constraint_requests": sum(constrained(row) for row in rows),
        "actual_q_u": [
            {"q": q, "u": u, "episodes": count}
            for (q, u), count in Counter(
                (row.get("actual_q"), row.get("actual_u")) for row in rows
            ).items()
        ],
        "statuses": dict(Counter(row.get("status") for row in rows)),
        "failures": dict(
            Counter(
                row.get("failure_reason") or "unspecified"
                for row in rows
                if row.get("task_success") is not True
            )
        ),
        **{
            key: {
                "known_total": round(sum(row.get(key) or 0 for row in rows), 6),
                "missing": sum(row.get(key) is None for row in rows),
            }
            for key in ("steps_executed", "simulator_duration_s", "tool_calls", "wall_s")
        },
    }


def learning_cost(root: Path, block: dict, slots: dict) -> dict:
    directory = root / "blocks" / block["id"]
    shared_source = receipts(directory / "shared" / "development")
    shared_selection = receipts(directory / "shared" / "selection")
    shared = [row for _, row in shared_source + shared_selection]
    complete = (
        len(shared_source) == slots["shared_source_per_block"]
        and len(shared_selection) == slots["shared_parent_selection_per_block"]
        and all(verified_rollout(path, row) for path, row in shared_source + shared_selection)
    )
    arms = {}
    for arm in ARMS:
        arm_dir = directory / arm
        dev_records = receipts(arm_dir / "development")
        selection_records = receipts(arm_dir / "selection")
        development = [row for _, row in dev_records]
        selection = [row for _, row in selection_records]
        complete &= (
            len(development) == sum(slots["own_development_per_arm_and_block"])
            and len(selection) == slots["own_candidate_selection_per_arm_and_block"]
            and all(
                verified_rollout(path, row, allow_unavailable=True) for path, row in dev_records
            )
            and all(verified_rollout(path, row) for path, row in selection_records)
        )
        arms[arm] = {
            "charged_learning": rollout_cost(shared + development + selection),
            "own_development": rollout_cost(development),
            "own_selection": rollout_cost(selection),
            "expected_charged_learning": slots["charged_learning_per_arm_and_block"],
        }
        for artifact in ("finalist.json", "frozen/manifest.json"):
            path = arm_dir / artifact
            if path.is_file():
                arms[arm][artifact] = str(path)
    diagnostic = directory / "shared" / "route-diagnostic.json"
    return {
        "block": block["id"],
        "complete": complete,
        "common_learning": rollout_cost(shared),
        "arms": arms,
        "fixed_data_diagnostic": str(diagnostic) if diagnostic.is_file() else None,
    }


def actor_cost(root: Path, planned: int, config: dict, expected_slots: dict | None = None) -> dict:
    rows = []
    for path, row in receipts(root):
        call = path.parent
        dispatch = call / "dispatch.json"
        marker = dispatch if dispatch.is_file() else call / "host-attempt.json"
        submitted = call / "submitted-prompt.txt"
        isolation = call / "isolation.json"
        cli = call / "cli.json"
        binding = read(call / "slot.json") if (call / "slot.json").is_file() else {}
        start = read(marker) if marker.is_file() else {}
        training = expected_slots is not None or bool(binding) or dispatch.is_file()
        iso = read(isolation).get("valid") if isolation.is_file() else None
        prompt = call / "prompt.txt"
        tracked = (
            bool(row.get("dispatch"))
            and bool(start)
            and prompt.is_file()
            and prompt.stat().st_size == row.get("input_bytes")
            and (not row.get("raw_response") or (call / row["raw_response"]).is_file())
        )
        if training:
            expected = expected_slots.get(call.name) if expected_slots is not None else None
            tracked &= (
                dispatch.is_file()
                and submitted.is_file()
                and prompt.is_file()
                and submitted.read_bytes() == prompt.read_bytes()
                and start.get("slot") == binding.get("slot") == call.name
                and start.get("backend") == row["backend"]
                and (
                    expected_slots is None
                    or (binding.get("block"), binding.get("arm"), binding.get("kind")) == expected
                )
                and (
                    row["backend"] != "codex exec"
                    or (iso is True and cli.is_file() and bool(read(cli).get("version")))
                )
            )
        else:
            tracked &= bool(start.get("cli_version"))
        rows.append(
            {
                **row,
                "slot": call.name,
                "receipt": str(path),
                "cli_version": (
                    read(cli).get("version") if cli.is_file() else start.get("cli_version")
                ),
                "tracked": tracked,
                "registered_settings": all(
                    row.get(key) == config[key] for key in ("backend", "model", "reasoning_effort")
                ),
                "isolated": iso,
            }
        )
    ids = [row["dispatch"] for row in rows if row.get("dispatch")]
    usages = [row["usage"] for row in rows if row.get("usage") is not None]
    usage = Counter()
    for item in usages:
        usage.update({key: value for key, value in item.items() if type(value) is int})
    return {
        "registered_denominator": planned,
        "recorded_receipts": len(rows),
        "started_slots": sorted(
            path.parent.name
            for pattern in ("*/dispatch.json", "*/host-attempt.json")
            for path in root.glob(pattern)
        ),
        "entered_turns": sum(row["entered_calls"] for row in rows),
        "completed_turns": sum(row["completed_calls"] for row in rows),
        "reported_retries": sum(row.get("retry_count", 0) for row in rows),
        "metered_calls": len(usages),
        "known_usage": [{"metric": key, "count": value} for key, value in sorted(usage.items())],
        "actor_wall_s_sum": round(sum(row["wall_s"] for row in rows), 6),
        "unique_dispatches": len(set(ids)) == len(ids),
        "auditable": len(rows) == planned
        and len(ids) == len(set(ids)) == planned
        and (expected_slots is None or {row["slot"] for row in rows} == set(expected_slots))
        and all(
            row["tracked"]
            and row["registered_settings"]
            and row["isolated"] is not False
            and row["entered_calls"] == row["completed_calls"] == 1
            for row in rows
        ),
        "slots": rows,
    }


def feasibility_status(directory: Path, config: dict, task: dict) -> dict | None:
    summary_path = directory / "summary.json"
    if not summary_path.is_file():
        return None
    summary = read(summary_path)
    schedule = read(directory / "schedule.json")
    registered = {row["slot"]: row for row in schedule}
    rows = summary["receipts"]
    by_case = {(row["seed"], row["condition"], row["u"]): row for row in rows}
    matches = [(row["seed"], row["condition"]) for row in rows if row["u"] == "feedback"]
    expected = {
        (seed, condition, program)
        for condition, seeds in config["confirmation_seeds_by_condition"].items()
        for seed in seeds
        for program in config["programs"]
    }
    pairs = []
    complete = (
        len(rows) == len(by_case) == len(registered) == config["confirmation_requests"]
        and set(by_case) == expected
        and {row["slot"] for row in rows} == set(registered)
        and all(
            (path := directory / row["slot"] / "receipt.json").is_file()
            and read(path) == row
            and verified_rollout(path, row)
            and row["goal"] == task["goal"]
            and row["max_steps"] == task["max_steps_per_request"]
            and row["timeout_s"] == task["timeout_s_per_request"]
            and all(
                row[key] == registered[row["slot"]][key]
                for key in ("seed", "condition", "u", "goal", "max_steps", "timeout_s")
            )
            for row in rows
        )
    )
    for seed, condition in matches:
        left, right = (by_case.get((seed, condition, name)) for name in ("feedback", "hand-upper"))
        if left is None or right is None:
            complete = False
            continue
        endpoints = []
        for row in (left, right):
            pair_path = directory / (row.get("run_dir") or ".") / "pair.json"
            evidence = read(pair_path) if pair_path.is_file() else {}
            endpoint = evidence.get("host_evaluation", {}).get("final", {})
            opened = endpoint.get("first_open_step")
            pressed = endpoint.get("first_press_after_open_step")
            complete &= evidence.get("run_id") == row["run_id"] and bool(endpoint)
            if row["task_success"]:
                complete &= (
                    opened is not None
                    and pressed is not None
                    and opened < pressed
                    and endpoint.get("hand_clear") is True
                    and endpoint.get("slider_open") is True
                    and endpoint.get("button_contact") is False
                    and endpoint["button_peak_travel_after_open_m"]
                    >= endpoint["button_required_travel_m"]
                )
            endpoints.append(endpoint)
        pairs.append(
            {
                "seed": seed,
                "condition": condition,
                "common_success": left["task_success"],
                "common_program_ok": left["program_ok"],
                "reference_success": right["task_success"],
                "common_constraint": constrained(left),
                "reference_constraint": constrained(right),
                "common_failure": left["failure_reason"],
                "common_steps": left["steps_executed"],
                "reference_steps": right["steps_executed"],
                "common_endpoint": endpoints[0],
                "reference_endpoint": endpoints[1],
            }
        )
    reference_ready = complete and all(
        row["reference_success"] and not row["reference_constraint"] for row in pairs
    )
    natural_failures = Counter(
        row["condition"]
        for row in pairs
        if not row["common_success"]
        and row["common_program_ok"]
        and row["common_endpoint"].get("slider_open")
        and row["common_endpoint"].get("first_press_after_open_step") is None
        and (row["common_endpoint"].get("button_contact_steps") or 0) > 0
        and row["common_endpoint"].get("button_peak_travel_after_open_m", float("inf"))
        < row["common_endpoint"].get("button_required_travel_m", 0)
        and not row["common_constraint"]
    )
    budget_threshold = config["admission"]["any_of"]["deployment_step_gap"][
        "min_paired_total_control_step_reduction_on_each_reset"
    ]
    costly = Counter(
        row["condition"]
        for row in pairs
        if row["common_steps"] is not None
        and row["reference_steps"] is not None
        and row["common_steps"] - row["reference_steps"] >= budget_threshold
    )
    cost_gap = (
        reference_ready
        and all(row["common_success"] and not row["common_constraint"] for row in pairs)
        and any(count == config["independent_resets_per_condition"] for count in costly.values())
    )
    task_gap = reference_ready and any(
        fails == config["independent_resets_per_condition"] for fails in natural_failures.values()
    )
    return {
        "evidence": str(summary_path),
        "complete": complete,
        "reference_ready": reference_ready,
        "task_gap": task_gap,
        "cost_gap": cost_gap,
        "passed": bool(task_gap or cost_gap) if complete else None,
        "pairs": pairs,
    }


def confirmed_block(root: Path, block: dict, protocol: dict) -> dict:
    gate = protocol["admission"]
    expected = set(
        zip(block["confirmation_seeds"], protocol["condition_order"]["confirmation"], strict=True)
    )
    outcomes = {}
    summaries = {}
    complete = True
    for arm in ARMS:
        arm_dir = root / "blocks" / block["id"] / arm
        selected = arm_dir / "frozen" / "program.py"
        manifest_path = selected.with_name("manifest.json")
        manifest = read(manifest_path) if manifest_path.is_file() else {}
        rows = receipts(arm_dir / "confirmation")
        by_case = {(row["seed"], row["condition"]): row for _, row in rows}
        outcomes[arm] = by_case
        summaries[arm] = rollout_cost(list(by_case.values()))
        summaries[arm]["scheduled"] = len(expected)
        complete &= (
            set(by_case) == expected
            and len(rows) == len(expected)
            and selected.is_file()
            and bool(manifest.get("version"))
            and all(
                verified_rollout(path, row)
                and row["partition"] == "confirmation"
                and row["version"] == manifest["version"]
                and (path.parent / "program.py").read_bytes() == selected.read_bytes()
                for path, row in rows
            )
        )
    effects = {}
    for arm in ("B", "C"):
        matched = sorted(expected & outcomes["A"].keys() & outcomes[arm].keys())
        pairs = [(outcomes["A"][case], outcomes[arm][case]) for case in matched]
        gains = sum(left["task_success"] and not right["task_success"] for left, right in pairs)
        losses = sum(right["task_success"] and not left["task_success"] for left, right in pairs)
        both_success_steps = [
            left["steps_executed"] - right["steps_executed"]
            for left, right in pairs
            if left["task_success"] and right["task_success"]
        ]
        constraint_delta = sum(constrained(left) - constrained(right) for left, right in pairs)
        effects[arm] = {
            "matched": len(pairs),
            "gains": gains,
            "losses": losses,
            "net_complete_success_rate": (gains - losses) / len(expected) if complete else None,
            "constraint_request_delta": constraint_delta,
            "both_success_pairs": len(both_success_steps),
            "mean_both_success_step_delta": (
                mean(both_success_steps) if both_success_steps else None
            ),
            "threshold_met": complete
            and gains - losses >= gate["min_net_complete_successes_per_block_per_comparator"]
            and constraint_delta <= gate["max_increase_in_constraint_violations_per_comparison"]
            and summaries["A"]["constraint_requests"] <= gate["max_joint_constraint_violations"],
        }
    return {"block": block["id"], "complete": complete, "arms": summaries, "A_minus": effects}


def report(config: dict, root: Path, blocker: str | None) -> dict:
    pilot = config["three_arm_pilot"]
    comparison = root / "comparison"
    transport = actor_cost(root / "transport", config["actor"]["smoke_calls"], config["actor"])
    expected_slots = {
        f"{block['id']}-{arm}-{kind}": (block["id"], arm, kind)
        for block in pilot["blocks"]
        for arm in ARMS
        for kind in STAGES[arm]
    }
    learning = actor_cost(
        comparison / "actors",
        config["actor"]["comparison_calls_total"],
        config["actor"],
        expected_slots,
    )
    blocks = [confirmed_block(comparison, block, pilot) for block in pilot["blocks"]]
    sources = [learning_cost(comparison, block, pilot["slots"]) for block in pilot["blocks"]]
    groups = {
        path.name: rollout_cost([row for _, row in receipts(path) if "task_success" in row])
        for path in sorted(root.iterdir())
        if path.is_dir()
    }
    m2_report = root / "m2-replay" / "summary.json"
    feasibility = feasibility_status(
        root / Path(config["outputs"]["feasibility"]).name, config["feasibility"], config["task"]
    )
    m2 = read(m2_report) if m2_report.is_file() else {}
    rollout_rows = [row for _, row in receipts(comparison / "blocks") if "task_success" in row]
    run_ids = [row["run_id"] for row in rollout_rows if row.get("run_id")]
    ready = (
        len(blocks) == pilot["admission"]["required_independent_learning_blocks"]
        and all(block["complete"] for block in blocks)
        and all(block["complete"] for block in sources)
        and len(rollout_rows) == pilot["slots"]["physical_requests_total"]
        and len(run_ids) == len(set(run_ids))
        and all(
            row["max_steps"] == config["task"]["max_steps_per_request"]
            and row["timeout_s"] == config["task"]["timeout_s_per_request"]
            and row["goal"] == config["task"]["goal"]
            for row in rollout_rows
        )
        and transport["auditable"]
        and learning["auditable"]
        and m2.get("passed") is True
    )
    repeated = {
        arm: all(block["A_minus"][arm]["threshold_met"] for block in blocks) for arm in ("B", "C")
    }
    if blocker:
        decision = "运行条件受阻"
    elif feasibility and feasibility.get("passed") is False:
        decision = "任务筛查未通过"
    elif not ready or not feasibility or feasibility.get("passed") is not True:
        decision = "证据不足"
    elif all(repeated.values()):
        decision = "可启动 M3"
    elif repeated["B"]:
        decision = "机制线索，强 ASPIRE 对照未达门槛"
    else:
        decision = "效果未达到门槛"
    return {
        "protocol": config["id"],
        "decision": decision,
        "blocker": blocker,
        "feasibility": feasibility,
        "m2_archive_replay": str(m2_report) if m2 else None,
        "comparison_evidence_complete": ready,
        "success_delta_A_minus": {
            arm: mean(block["A_minus"][arm]["net_complete_success_rate"] for block in blocks)
            if all(block["complete"] for block in blocks)
            else None
            for arm in ("B", "C")
        },
        "reproduced_effect_A_minus": repeated,
        "comparison_confirmation": blocks,
        "comparison_learning": sources,
        "budget": {
            "actor_transport_only": transport,
            "actor_learning_only": learning,
            "simulation_by_output_group": groups,
            "interrupted_confirmations": [
                {"record": str(path), **read(path)}
                for path in sorted(
                    root.glob("confirmation-task-interrupted-*/facility-interruption.json")
                )
            ],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/geoevo/m3-admission.json"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/m3-admission"))
    parser.add_argument("--summary-file", type=Path)
    parser.add_argument("--blocker", help="Observed unresolved facility failure, if applicable")
    args = parser.parse_args()
    summary = report(read(args.config), args.output_root, args.blocker)
    atomic_json(args.summary_file or args.output_root / "admission-summary.json", summary)
    print(summary["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
