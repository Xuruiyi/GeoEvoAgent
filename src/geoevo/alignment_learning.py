"""Paired source acquisition and frozen decisions for alignment V3."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from inspect import getsource
from itertools import combinations, product
import json
import math

import numpy as np
from scipy.special import digamma

ARMS = ("DEC", "BAL", "ENT", "SRC")
PROXIES = ("wide", "position", "yaw", "mixed")
FAILURES = ("action_failed", "not_reached", "missing_read")
STATUSES = ("observed", *FAILURES, "unknown")
VERSION = "alignment-effects-v1"
PRIOR_MASS = 0.5
PAIR_COST = 2
_SCORE_PRECISION = 13


def _nonnegative(value: float) -> bool:
    return math.isfinite(value) and value >= 0


@dataclass(frozen=True)
class Requirement:
    """Public tolerances for a stable, clear state and optional transfer."""

    position_tolerance_m: float
    yaw_tolerance_rad: float
    requires_transfer: bool = True

    def __post_init__(self):
        if not all(map(_nonnegative, (self.position_tolerance_m, self.yaw_tolerance_rad))):
            raise ValueError("Workorder tolerances must be nonnegative and finite")


@dataclass(frozen=True)
class EffectDesign:
    """Registered bins, margins, proxy requests and tie order shared by all arms."""

    contexts: tuple[str, ...]
    actions: tuple[str, ...]
    proxy: Mapping[str, Requirement]
    position_margin_m: float
    yaw_margin_rad: float
    cost_edges_steps: tuple[int, ...]
    position_edges_m: tuple[float, ...] = ()
    yaw_edges_rad: tuple[float, ...] = ()

    def __post_init__(self):
        if len(self.contexts) != 2 or len(set(self.contexts)) != 2:
            raise ValueError("The design requires two distinct public contexts")
        if len(self.actions) not in (2, 4) or len(set(self.actions)) != len(self.actions) or "C" in self.actions:
            raise ValueError("The design requires two or four distinct actions excluding C")
        if set(self.proxy) != set(PROXIES):
            raise ValueError("Register wide, position, yaw and mixed proxy requests")
        if not all(map(_nonnegative, (self.position_margin_m, self.yaw_margin_rad))):
            raise ValueError("Readout margins must be nonnegative and finite")
        object.__setattr__(self, "proxy", {name: self.proxy[name] for name in PROXIES})
        for edges in (self.position_edges_m, self.yaw_edges_rad, self.cost_edges_steps):
            if tuple(sorted(set(edges))) != edges or not all(map(_nonnegative, edges)):
                raise ValueError("Bin edges must be nonnegative, finite and strictly increasing")
        for name, tolerance, margin in (
            ("position_edges_m", "position_tolerance_m", self.position_margin_m),
            ("yaw_edges_rad", "yaw_tolerance_rad", self.yaw_margin_rad),
        ):
            edges = set(getattr(self, name))
            edges.update(getattr(goal, tolerance) - margin for goal in self.proxy.values())
            object.__setattr__(self, name, tuple(sorted(edge for edge in edges if edge >= 0)))

    @classmethod
    def from_dict(cls, data: Mapping) -> EffectDesign:
        """Restore the registered design from JSON."""
        return cls(
            contexts=tuple(data["contexts"]),
            actions=tuple(data["actions"]),
            proxy={name: Requirement(**value) for name, value in data["proxy"].items()},
            position_margin_m=data["position_margin_m"],
            yaw_margin_rad=data["yaw_margin_rad"],
            cost_edges_steps=tuple(data["cost_edges_steps"]),
            position_edges_m=tuple(data.get("position_edges_m", ())),
            yaw_edges_rad=tuple(data.get("yaw_edges_rad", ())),
        )

    def tolerances(self) -> tuple[float, float]:
        """Return the calibration margins for position and yaw."""
        return self.position_margin_m, self.yaw_margin_rad


@dataclass(frozen=True)
class EffectRow:
    """Public effect receipt projected from a single registered native run."""

    run_id: str | None
    layout_id: str
    context: str
    action: str
    status: str
    position_error_m: float | None = None
    yaw_error_rad: float | None = None
    stable: bool | None = None
    clear: bool | None = None
    cost_steps: int | None = None
    source_compliant: bool = False
    connected: bool = False
    pair_id: str | None = None

    def __post_init__(self):
        if not self.layout_id or self.status not in STATUSES:
            raise ValueError("Unregistered effect layout or status")
        if self.status != "unknown" and not self.run_id:
            raise ValueError("A physical effect requires its original native run ID")
        if self.status == "observed" and (
            self.position_error_m is None
            or not _nonnegative(self.position_error_m)
            or self.yaw_error_rad is None
            or not math.isfinite(self.yaw_error_rad)
            or abs(self.yaw_error_rad) > math.pi
            or type(self.stable) is not bool
            or type(self.clear) is not bool
            or type(self.connected) is not bool
            or type(self.cost_steps) is not int
            or self.cost_steps < 0
        ):
            raise ValueError("Observed effects require finite geometry, readiness and actual cost")


@dataclass(frozen=True)
class ValidationRow:
    """Host-only comparison of a public effect against native physical evidence."""

    effect: EffectRow
    native_position_error_m: float | None = None
    native_yaw_error_rad: float | None = None
    native_stable: bool | None = None
    native_clear: bool | None = None
    native_connected: bool | None = None
    violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class PairScore:
    """Score of a legal action pair at a given public context."""

    context: str
    actions: tuple[str, str]
    score: float
    action_visits: tuple[int, int]
    context_visits: int


def alignment_accepts(position, yaw, stable, clear, connected, requirement, margins):
    """Test the conjunction conservatively at the public measurement boundary."""
    return (
        position is not None
        and yaw is not None
        and position <= requirement["position_tolerance_m"] - margins[0]
        and abs(yaw) <= requirement["yaw_tolerance_rad"] - margins[1]
        and stable is True
        and clear is True
        and (not requirement["requires_transfer"] or connected is True)
    )


def alignment_frozen_decision(table, context, requirement, valid, allowed_actions=None):
    """Rank only supported actions using the same code on the host and in CaP."""
    if not valid or context not in table["rows"]:
        return {"action": "C", "reason": "invalid_or_out_of_scope", "ranking": []}
    permitted = table["actions"] if allowed_actions is None else allowed_actions
    ranking = []
    for index, action in enumerate(table["actions"]):
        row = table["rows"][context].get(action)
        if action not in permitted or row is None:
            continue
        evidence = []
        for run_id, position, yaw, stable, clear, connected in row["evidence"]:
            if alignment_accepts(
                position, yaw, stable, clear, connected, requirement, table["margins"]
            ):
                evidence.append(run_id)
        if not evidence:
            continue
        probability = 0.0
        for position, yaw, stable, clear, connected, mass in row["posterior"]:
            if alignment_accepts(
                position, yaw, stable, clear, connected, requirement, table["margins"]
            ):
                probability += mass
        ranking.append(
            {
                "action": action,
                "expected_compatibility": round(probability, 13),
                "expected_cost_steps": row["expected_cost_steps"],
                "sources": evidence,
                "support_runs": [item[0] for item in row["evidence"]],
                "order": index,
            }
        )
    if not ranking:
        return {"action": "C", "reason": "no_supported_action", "ranking": []}
    ranking.sort(
        key=lambda row: (-row["expected_compatibility"], row["expected_cost_steps"], row["order"])
    )
    return {"action": ranking[0]["action"], "reason": "supported", "ranking": ranking}


def _categories(design: EffectDesign) -> tuple:
    return (
        *FAILURES,
        *product(
            (*design.position_edges_m, None),
            (*design.yaw_edges_rad, None),
            (False, True),
            (False, True),
            (False, True),
            (*design.cost_edges_steps, None),
        ),
    )


def _category(design: EffectDesign, row: EffectRow):
    if row.status != "observed":
        return row.status
    position = (*design.position_edges_m, None)[
        bisect_left(design.position_edges_m, row.position_error_m)
    ]
    yaw = (*design.yaw_edges_rad, None)[bisect_left(design.yaw_edges_rad, abs(row.yaw_error_rad))]
    cost = (*design.cost_edges_steps, None)[bisect_left(design.cost_edges_steps, row.cost_steps)]
    return position, yaw, row.stable, row.clear, row.connected, cost


def _records(design: EffectDesign, rows: Iterable[EffectRow]) -> tuple[EffectRow, ...]:
    found = {}
    layout_context = {}
    native_ids = set()
    for row in rows:
        if row.context not in design.contexts or row.action not in design.actions:
            raise ValueError("Effect receipt outside the registered menu")
        if layout_context.setdefault(row.layout_id, row.context) != row.context:
            raise ValueError("A layout cannot belong to two public contexts")
        key = row.layout_id, row.action
        if found.get(key) == row:
            continue
        if key in found or (row.run_id and row.run_id in native_ids):
            raise ValueError("An independent layout/action or native run is recorded twice")
        found[key] = row
        if row.run_id:
            native_ids.add(row.run_id)
    return tuple(sorted(found.values(), key=lambda row: (row.context, row.action, row.layout_id)))


def _independent(first: Iterable[EffectRow], second: Iterable[EffectRow]) -> None:
    earlier = tuple(first)
    later = tuple(second)
    if {row.layout_id for row in earlier} & {row.layout_id for row in later} or {
        row.run_id for row in earlier if row.run_id
    } & {row.run_id for row in later if row.run_id}:
        raise ValueError("Source partitions must use independent layouts and native runs")


def _validation_rows(design: EffectDesign, rows: Iterable[ValidationRow]) -> dict:
    panel = tuple(rows)
    effects = _records(design, (row.effect for row in panel))
    expected = {(context, action) for context in design.contexts for action in design.actions}
    cells = {(row.effect.context, row.effect.action): row for row in panel}
    if len(panel) != len(effects) or len(panel) != len(expected) or cells.keys() != expected:
        raise ValueError("Each validation partition requires one receipt per context and action")
    for context in design.contexts:
        if len({row.layout_id for row in effects if row.context == context}) != 1:
            raise ValueError("Match all validation actions on one layout per context")
    return cells


def _validation_errors(design: EffectDesign, row: ValidationRow) -> tuple[str, ...]:
    effect = row.effect
    errors = ["physical_violation"] if row.violations else []
    if effect.status != "observed":
        return (*errors, effect.status)
    if (
        row.native_position_error_m is None
        or not _nonnegative(row.native_position_error_m)
        or row.native_yaw_error_rad is None
        or not math.isfinite(row.native_yaw_error_rad)
        or any(
            type(value) is not bool
            for value in (row.native_stable, row.native_clear, row.native_connected)
        )
    ):
        return (*errors, "missing_native_read")
    if abs(effect.position_error_m - row.native_position_error_m) > design.position_margin_m:
        errors.append("position_readout_error")
    yaw_error = math.remainder(effect.yaw_error_rad - row.native_yaw_error_rad, math.tau)
    if abs(yaw_error) > design.yaw_margin_rad:
        errors.append("yaw_readout_error")
    for name in PROXIES:
        goal = asdict(design.proxy[name])
        public_ready = alignment_accepts(
            effect.position_error_m,
            effect.yaw_error_rad,
            effect.stable,
            effect.clear,
            effect.connected,
            goal,
            design.tolerances(),
        )
        native_ready = alignment_accepts(
            row.native_position_error_m,
            row.native_yaw_error_rad,
            row.native_stable,
            row.native_clear,
            row.native_connected,
            goal,
            (0, 0),
        )
        if public_ready and not native_ready:
            errors.append("false_readiness")
            break
    if any(
        getattr(effect, field) != getattr(row, f"native_{field}")
        for field in ("stable", "clear", "connected")
    ):
        errors.append("readiness_readout_error")
    return tuple(errors)


def _pair_kg(
    alpha_left: np.ndarray,
    alpha_right: np.ndarray,
    current: np.ndarray,
    other: np.ndarray,
) -> float:
    """Exactly integrate the product posterior for binary utility per proxy."""
    total_left, total_right = alpha_left.sum(), alpha_right.sum()
    left, right = current
    after = np.zeros(len(left))
    # The expected sum of maxima can be integrated one proxy at a time.
    # Within a proxy, all joint categories sharing its reward have identical updates.
    for left_reward, right_reward in product((0, 1), repeat=2):
        probability_left = left if left_reward else 1 - left
        probability_right = right if right_reward else 1 - right
        updated_left = (total_left * left + left_reward) / (total_left + 1)
        updated_right = (total_right * right + right_reward) / (total_right + 1)
        best = np.maximum(other, np.maximum(updated_left, updated_right))
        after += probability_left * probability_right * best
    before = np.maximum(other, np.maximum(left, right))
    # The pair modifies a single context with fixed weight 1/2.
    return max(0.0, float(np.mean(after - before))) / (2 * PAIR_COST)


def _entropy_gain(alpha: np.ndarray) -> float:
    """Expected reduction in Dirichlet parameter entropy after one categorical sample."""
    probability = alpha / alpha.sum()
    log_weight = digamma(alpha + 1) - digamma(alpha.sum() + 1)
    return float(probability @ (log_weight - np.log(probability)))


class EffectModel:
    """Fit common Dirichlet rows, then rank available matched source requests."""

    def __init__(
        self,
        design: EffectDesign,
        *,
        prior: Iterable[EffectRow] = (),
        learning: Iterable[EffectRow] = (),
    ):
        self.design = design
        self.prior = _records(design, prior)
        self.learning = _records(design, learning)
        _independent(self.prior, self.learning)
        self._categories = _categories(design)
        self._category_index = {category: idx for idx, category in enumerate(self._categories)}
        self._initial_mass = PRIOR_MASS / len(self._categories)
        self._cells = tuple(product(design.contexts, design.actions))
        self._counts = {
            key: np.full(len(self._categories), self._initial_mass) for key in self._cells
        }
        self._visits = Counter((row.context, row.action) for row in self.learning)
        for row in (*self.prior, *self.learning):
            if row.status != "unknown":
                index = self._category_index[_category(design, row)]
                self._counts[row.context, row.action][index] += 1

    def posterior(self, context: str, action: str) -> np.ndarray:
        """Return the probabilities of registered joint categories for one row."""
        alpha = self._counts[context, action]
        return alpha / alpha.sum()

    def rank_pairs(
        self,
        arm: str,
        available: Mapping[str, Sequence[str]] | None = None,
    ) -> tuple[PairScore, ...]:
        """Score every legal pair before any physical observation of the current round."""
        if arm not in ARMS:
            raise ValueError(f"Unknown sampling arm {arm!r}")
        choices = (
            dict.fromkeys(self.design.contexts, self.design.actions)
            if available is None
            else available
        )
        if not choices.keys() <= set(self.design.contexts) or any(
            not set(actions) <= set(self.design.actions) for actions in choices.values()
        ):
            raise ValueError("Available pairs include unregistered contexts or actions")
        if arm in {"DEC", "SRC"}:
            goals = PROXIES if arm == "DEC" else ("wide",)
            rewards = np.array(
                [
                    [
                        not isinstance(category, str)
                        and alignment_accepts(
                            *category[:-1],
                            asdict(self.design.proxy[name]),
                            self.design.tolerances(),
                        )
                        for category in self._categories
                    ]
                    for name in goals
                ]
            )
            predictions = {key: rewards @ self.posterior(*key) for key in self._cells}
        if arm == "ENT":
            entropy = {key: _entropy_gain(self._counts[key]) for key in self._cells}
        ranked = []
        tie_order = []
        for context in self.design.contexts:
            legal = [action for action in self.design.actions if action in choices.get(context, ())]
            visits = sum(self._visits[context, action] for action in self.design.actions)
            for left, right in combinations(legal, 2):
                pair_visits = self._visits[context, left], self._visits[context, right]
                if arm == "BAL":
                    score = -float(sum(pair_visits))
                elif arm == "ENT":
                    score = (entropy[context, left] + entropy[context, right]) / PAIR_COST
                else:
                    alternatives = [action for action in legal if action not in (left, right)]
                    other = np.zeros(len(goals))
                    for action in alternatives:
                        other = np.maximum(other, predictions[context, action])
                    score = _pair_kg(
                        self._counts[context, left],
                        self._counts[context, right],
                        np.array((predictions[context, left], predictions[context, right])),
                        other,
                    )
                ranked.append(PairScore(context, (left, right), score, pair_visits, visits))
                tie_order.append(
                    (-round(score, _SCORE_PRECISION), sum(pair_visits), visits, max(pair_visits))
                )
        if not ranked:
            raise ValueError("At least one legal matched pair is required")
        return tuple(
            ranked[index] for index in sorted(range(len(ranked)), key=tie_order.__getitem__)
        )

    def pick_pair(
        self, arm: str, available: Mapping[str, Sequence[str]] | None = None
    ) -> PairScore:
        """Choose the first registered pair in the sampling rank."""
        return self.rank_pairs(arm, available)[0]

    def freeze(self, selection: Iterable[ValidationRow]) -> FrozenSelector:
        """Use independent source selection to mask rows without refitting them."""
        selected = _validation_rows(self.design, selection)
        _independent((*self.prior, *self.learning), (row.effect for row in selected.values()))
        table = {
            "rows": {context: {} for context in self.design.contexts},
            "actions": list(self.design.actions),
            "margins": list(self.design.tolerances()),
        }
        ledger = []
        for context, action in self._cells:
            row = selected[context, action]
            current = [
                value
                for value in self.learning
                if (
                    (value.context, value.action) == (context, action)
                    and value.status == "observed"
                    and value.source_compliant
                )
            ]
            errors = list(_validation_errors(self.design, row))
            if len(current) < 2:
                errors.append("fewer_than_two_learning_layouts")
            if not row.effect.source_compliant:
                errors.append("selection_request_incomplete")
            enabled = not errors
            ledger.append(
                {
                    "context": context,
                    "action": action,
                    "enabled": enabled,
                    "learning_layouts": [value.layout_id for value in current],
                    "selection_run_id": row.effect.run_id,
                    "selection_layout_id": row.effect.layout_id,
                    "errors": errors,
                }
            )
            if enabled:
                table["rows"][context][action] = self._deployment_row(context, action, current)
        return FrozenSelector(
            design=self.design,
            table=table,
            selection=ledger,
            prior=self.prior,
            learning=self.learning,
        )

    def _deployment_row(self, context: str, action: str, current: list[EffectRow]) -> dict:
        combined = [
            row
            for row in self.prior
            if (
                (row.context, row.action) == (context, action)
                and row.status == "observed"
                and row.source_compliant
            )
        ] + current
        measured_cost = sum(value.cost_steps for value in combined) / len(combined)
        # Cost is a joint label for fitting and confirmation, but not a workorder constraint.
        joint = Counter()
        for category, probability in zip(self._categories, self.posterior(context, action)):
            if not isinstance(category, str) and category[2] and category[3]:
                joint[category[:-1]] += float(probability)
        return {
            "posterior": [[*effect, probability] for effect, probability in joint.items()],
            "expected_cost_steps": measured_cost,
            "evidence": [
                [
                    row.run_id,
                    row.position_error_m,
                    row.yaw_error_rad,
                    row.stable,
                    row.clear,
                    row.connected,
                ]
                for row in current
            ],
        }


@dataclass(frozen=True)
class FrozenSelector:
    """Independently selected support mask and immutable deployment inputs."""

    design: EffectDesign
    table: dict
    selection: list[dict]
    prior: tuple[EffectRow, ...]
    learning: tuple[EffectRow, ...]

    def to_dict(self) -> dict:
        """Return the versioned JSON payload and its source provenance."""
        return {
            "version": VERSION,
            "design": asdict(self.design),
            "table": deepcopy(self.table),
            "selection": deepcopy(self.selection),
            "prior": [asdict(row) for row in self.prior],
            "learning": [asdict(row) for row in self.learning],
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> FrozenSelector:
        """Restore a saved selector without refitting from source records."""
        if data.get("version") != VERSION:
            raise ValueError("Unsupported alignment effect version")
        return cls(
            design=EffectDesign.from_dict(data["design"]),
            table=deepcopy(data["table"]),
            selection=deepcopy(data["selection"]),
            prior=tuple(EffectRow(**row) for row in data["prior"]),
            learning=tuple(EffectRow(**row) for row in data["learning"]),
        )

    def selector_source(self) -> str:
        """Compile the shared selector with only public deployment state into CaP source."""
        ordered_table = json.loads(json.dumps(self.table, sort_keys=True, allow_nan=False))
        wrapper = (
            "def choose_action(context, requirement, valid, allowed_actions=None):\n"
            "    return alignment_frozen_decision(alignment_table, context, requirement,"
            " valid, allowed_actions)\n"
        )
        return "\n\n".join(
            (
                f"alignment_table = {ordered_table!r}",
                getsource(alignment_accepts),
                getsource(alignment_frozen_decision),
                wrapper,
            )
        )

    def choose(
        self,
        context: str,
        requirement: Requirement,
        *,
        valid: bool = True,
        allowed_actions: Sequence[str] | None = None,
    ) -> dict:
        """Choose a supported action from public input or return full closed-loop C."""
        return alignment_frozen_decision(
            self.table, context, asdict(requirement), valid, allowed_actions
        )

    def confirm(self, confirmation: Iterable[ValidationRow]) -> dict:
        """Score frozen predictions on independent data without mutating the selected rows."""
        confirmed = _validation_rows(self.design, confirmation)
        chosen = tuple(
            EffectRow(
                item["selection_run_id"],
                item["selection_layout_id"],
                item["context"],
                item["action"],
                "unknown",
            )
            for item in self.selection
        )
        _independent((*self.prior, *self.learning, *chosen), (r.effect for r in confirmed.values()))
        model = EffectModel(self.design, prior=self.prior, learning=self.learning)
        cells = []
        for (context, action), row in confirmed.items():
            effect = row.effect
            errors = _validation_errors(self.design, row)
            enabled = action in self.table["rows"][context]
            category = _category(self.design, effect)
            loss = None
            if effect.status != "unknown":
                probability = model.posterior(context, action)[model._category_index[category]]
                loss = -math.log(probability)
            cells.append(
                {
                    "run_id": effect.run_id,
                    "context": context,
                    "action": action,
                    "enabled": enabled,
                    "status": effect.status,
                    "violations": list(row.violations),
                    "errors": list(errors),
                    "neg_log_likelihood": loss,
                }
            )
        losses = [
            cell["neg_log_likelihood"] for cell in cells if cell["neg_log_likelihood"] is not None
        ]
        return {
            "requests": len(cells),
            "observed": sum(cell["status"] == "observed" for cell in cells),
            "prediction_count": len(losses),
            "mean_neg_log_likelihood": sum(losses) / len(losses) if losses else None,
            "false_readiness": sum("false_readiness" in cell["errors"] for cell in cells),
            "eligible": not any(cell["enabled"] and cell["errors"] for cell in cells),
            "cells": cells,
        }
