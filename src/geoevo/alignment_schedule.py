"""Register independent context, source round and goal cells for alignment."""

from __future__ import annotations

from dataclasses import asdict
from itertools import chain

from geoevo.experiments import ExperimentRequest

ACTIONS = ("center", "left", "right", "segmented")
CONTEXTS = ("negative", "positive")
SOURCE = "alignment_source"
TARGETS = ("alignment_position", "alignment_yaw")
ARMS = ("DEC", "BAL", "ENT", "SRC")
CONTROL = "C"
P0_STAGES = ("p0-development", "p0-qualification", "p0-target")
P0_LIMITS = dict(zip(P0_STAGES, (8, 8, 20), strict=True))
P1_STAGES = (
    "initialize",
    *(f"{arm}-round-{number}" for number in range(1, 5) for arm in ARMS),
    "selection",
    "confirmation",
    "target",
    "replacement",
)
P1_LIMITS = {
    stage: {"initialize": 4, "selection": 8, "confirmation": 8, "target": 40}.get(stage, 2)
    for stage in P1_STAGES
}
PARTITIONS = {
    "p0-development": "source_development",
    "p0-qualification": "source_qualification",
    "p0-target": "target_qualification",
    "selection": "source_selection",
    "confirmation": "source_confirmation",
    "target": "target_d0",
    "replacement": "target_evidence_replacement",
}


def layout_rows(config: dict) -> list:
    """Check the design independently of selected actions or source outcomes."""
    layouts = config["layouts"]
    if config["phase"] == "p0":
        if set(layouts) != set(P0_STAGES):
            raise ValueError("P0 requires development, independent source qualification and target qualification")
        panels = [(layouts[stage], 2, CONTEXTS) for stage in P0_STAGES]
    elif config["phase"] == "p1":
        if len(layouts) != 3:
            raise ValueError("P1 requires three independent source blocks")
        panels = []
        for block, layout in layouts.items():
            if (not block.isalnum() or set(layout) != {"initialize", "rounds", "selection", "confirmation", "target"}
                    or len(layout["rounds"]) != 4):
                raise ValueError("P1 requires four rounds and the registered partitions in each block")
            panels.extend([
                (layout["initialize"], 1, None),
                *((round_layout, 2, CONTEXTS) for round_layout in layout["rounds"]),
                (layout["selection"], 2, CONTEXTS),
                (layout["confirmation"], 2, CONTEXTS),
                (layout["target"], 4, CONTEXTS * 2),
            ])
    else:
        raise ValueError("Choose the P0 or P1 alignment design")
    seen = set()
    for rows, size, contexts in panels:
        if len(rows) != size or any(
            type(seed) is not int or seed < 1000 or context not in CONTEXTS for seed, context in rows
        ):
            raise ValueError("Malformed fresh layout assignment")
        if contexts and sorted(context for _, context in rows) != sorted(contexts):
            raise ValueError("The panel requires independently balanced context layouts")
        for seed, _ in rows:
            if seed in seen:
                raise ValueError("Layout identity reused across independent partitions or blocks")
            seen.add(seed)
    return sorted(seen)


def allocations(config: dict) -> dict:
    """Reserve the registered maxima; optional replacements are released at closure."""
    if config["phase"] == "p0":
        override = config.get("p0_stages", P0_STAGES)
        if not override or list(override) != [stage for stage in P0_STAGES if stage in override]:
            raise ValueError("P0 stages must follow the preregistered order")
        return {stage: P0_LIMITS[stage] for stage in override}
    return {f"{block}-{stage}": value for block in config["layouts"] for stage, value in P1_LIMITS.items()}


def _request(config: dict, stage: str, layout: list, goal: str, action: str, **sampling) -> ExperimentRequest:
    seed, context = layout
    role = sampling.get("arm", action)
    return ExperimentRequest(
        f"{seed}-{goal.removeprefix('alignment_')}-{role}-{action}", seed=seed,
        partition=PARTITIONS.get(stage, "source_development"), condition=context, goal=goal,
        q="empty", u=action, version=config["version"], **config["slot_limits"],
        sampling={"design": config["id"], "pair_id": f"{stage}:{seed}:{goal}",
                  "layout_id": f"{context}:{seed}", "context": context,
                  "p_q": None, "p_u": None, **sampling},
    )


def p0_requests(config: dict, stage: str) -> list[ExperimentRequest]:
    goals = TARGETS if stage == "p0-target" else (SOURCE,)
    actions = (*ACTIONS, CONTROL) if stage == "p0-target" else ACTIONS
    return [
        _request(config, stage, row, goal, action)
        for row in config["layouts"][stage] for goal in goals for action in actions
    ]


def p1_requests(config: dict, block: str, stage: str, selected: dict | None = None) -> list[ExperimentRequest]:
    panel = config["layouts"][block]
    if "-round-" in stage:
        arm, round_number = stage.split("-round-")
        if arm not in ARMS or selected is None:
            raise ValueError("A source round requires its registered arm and selected pair")
        a, b = selected["actions"]
        if a == b or a not in ACTIONS or b not in ACTIONS:
            raise ValueError("A physical pair must use two distinct legal actions")
        chosen = [row for row in panel["rounds"][int(round_number) - 1] if row[1] == selected["context"]]
        return [_request(config, stage, row, SOURCE, action, arm=arm, block=block)
                for row in chosen for action in (a, b)]
    if stage in ("initialize", "selection", "confirmation"):
        return [_request(config, stage, row, SOURCE, action, block=block)
                for row in panel[stage] for action in ACTIONS]
    if stage == "target":
        return [
            _request(config, stage, row, goal, CONTROL if arm == CONTROL else "frozen", arm=arm, block=block)
            for row in panel["target"] for goal in TARGETS for arm in (*ARMS, CONTROL)
        ]
    if stage == "replacement" and selected is not None:
        cells = {(row[0], goal): row for row in panel["target"] for goal in TARGETS}
        return [
            _request(config, stage, cells[(seed, goal)], goal, "frozen", arm="DEC-ENT", block=block)
            for seed, goal in selected["cells"]
        ]
    raise ValueError(f"Stage requires a registered selection: {stage}")


def schedule_rows(requests: list[ExperimentRequest], limit: int) -> list[dict]:
    ids = [row.slot for row in requests]
    if len(ids) != len(set(ids)) or len(ids) > limit:
        raise ValueError("Request schedule exceeds its preregistered denominator")
    return list(map(asdict, requests))


def physical_stages(config: dict):
    """Produce the same dispatch identifiers used in the budget."""
    if config["phase"] == "p0":
        yield from ((None, stage, stage) for stage in allocations(config))
    else:
        yield from chain.from_iterable(
            ((block, stage, f"{block}-{stage}") for stage in P1_STAGES) for block in config["layouts"]
        )
