"""Multi-criteria screening of technology options: weighted sum and TOPSIS.

Input is a decision matrix ``x_ij`` (option ``i``, criterion ``j``), a direction
per criterion (``benefit``: larger is better, ``cost``: smaller is better) and
non-negative weights, which are normalised to sum to one.

Weighted sum (min-max normalisation)::

    benefit: n_ij = (x_ij - min_j) / (max_j - min_j)
    cost:    n_ij = (max_j - x_ij) / (max_j - min_j)
    score_i = sum_j w_j n_ij          (n_ij = 1 for a criterion with max_j = min_j)

TOPSIS (Hwang and Yoon, 1981)::

    r_ij = x_ij / sqrt(sum_i x_ij^2)                 vector normalisation
    v_ij = w_j r_ij
    A+_j = max_i v_ij (benefit) or min_i v_ij (cost)   ideal
    A-_j = min_i v_ij (benefit) or max_i v_ij (cost)   anti-ideal
    D+_i = sqrt(sum_j (v_ij - A+_j)^2),  D-_i = sqrt(sum_j (v_ij - A-_j)^2)
    C_i  = D-_i / (D+_i + D-_i)                      closeness, 1 is best

A criterion whose values are all zero contributes nothing to TOPSIS. If all
options are identical, every closeness is reported as 0.5.

JSON input format::

    {
      "criteria": [{"name": "cost", "direction": "cost", "weight": 0.5}, ...],
      "options":  [{"name": "A", "values": {"cost": 1.2, ...}}, ...]
    }

Additional keys (units, descriptions, sources, notes) are allowed and ignored.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata

DIRECTIONS = ("benefit", "cost")


@dataclass(frozen=True)
class DecisionProblem:
    """A validated decision matrix.

    ``matrix`` has one row per option and one column per criterion; ``weights``
    are stored as given (they are normalised inside the ranking functions).
    """

    options: tuple[str, ...]
    criteria: tuple[str, ...]
    directions: tuple[str, ...]
    weights: tuple[float, ...]
    matrix: np.ndarray

    def __post_init__(self) -> None:
        _validate(self.matrix, self.weights, self.directions)
        if self.matrix.shape != (len(self.options), len(self.criteria)):
            raise ValueError("matrix shape does not match the numbers of options and criteria")
        for label, names in (("option", self.options), ("criterion", self.criteria)):
            if len(set(names)) != len(names):
                raise ValueError(f"duplicate {label} names")

    def with_weights(self, weights: Mapping[str, float]) -> "DecisionProblem":
        """Return a copy in which the weights of the named criteria are replaced."""
        unknown = [name for name in weights if name not in self.criteria]
        if unknown:
            raise ValueError(f"weights given for unknown criteria: {', '.join(unknown)}")
        merged = tuple(
            float(weights.get(name, old)) for name, old in zip(self.criteria, self.weights)
        )
        return DecisionProblem(self.options, self.criteria, self.directions, merged, self.matrix)


def _validate(matrix: np.ndarray, weights: Sequence[float], directions: Sequence[str]) -> None:
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 1:
        raise ValueError("the decision matrix needs at least two options and one criterion")
    if not np.isfinite(matrix).all():
        raise ValueError("the decision matrix contains missing or non-finite values")
    if len(weights) != matrix.shape[1] or len(directions) != matrix.shape[1]:
        raise ValueError("weights and directions need one entry per criterion")
    bad = [d for d in directions if d not in DIRECTIONS]
    if bad:
        raise ValueError(f"direction must be 'benefit' or 'cost', got {bad[0]!r}")
    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("weights must be finite and non-negative")
    if sum(weights) <= 0:
        raise ValueError("at least one weight must be greater than zero")


def _prepare(
    matrix: Sequence[Sequence[float]], weights: Sequence[float], directions: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(matrix, dtype=float)
    weight_list = [float(w) for w in weights]
    _validate(values, weight_list, directions)
    normalised = np.array(weight_list) / sum(weight_list)
    is_benefit = np.array([d == "benefit" for d in directions])
    return values, normalised, is_benefit


def weighted_sum_scores(
    matrix: Sequence[Sequence[float]], weights: Sequence[float], directions: Sequence[str]
) -> np.ndarray:
    """Weighted-sum score per option using min-max normalisation (1 is best)."""
    values, w, is_benefit = _prepare(matrix, weights, directions)
    low = values.min(axis=0)
    span = values.max(axis=0) - low
    safe_span = np.where(span > 0, span, 1.0)
    scaled = (values - low) / safe_span
    scaled = np.where(is_benefit, scaled, 1.0 - scaled)
    scaled = np.where(span > 0, scaled, 1.0)
    return scaled @ w


def topsis_scores(
    matrix: Sequence[Sequence[float]], weights: Sequence[float], directions: Sequence[str]
) -> np.ndarray:
    """TOPSIS closeness coefficient per option (1 is best), see module docstring."""
    values, w, is_benefit = _prepare(matrix, weights, directions)
    norms = np.sqrt((values**2).sum(axis=0))
    weighted = values / np.where(norms > 0, norms, 1.0) * w
    ideal = np.where(is_benefit, weighted.max(axis=0), weighted.min(axis=0))
    anti_ideal = np.where(is_benefit, weighted.min(axis=0), weighted.max(axis=0))
    d_plus = np.sqrt(((weighted - ideal) ** 2).sum(axis=1))
    d_minus = np.sqrt(((weighted - anti_ideal) ** 2).sum(axis=1))
    total = d_plus + d_minus
    return np.where(total > 0, d_minus / np.where(total > 0, total, 1.0), 0.5)


def parse_problem(data: Mapping) -> DecisionProblem:
    """Build a :class:`DecisionProblem` from the JSON structure in the module docstring."""
    if not isinstance(data, Mapping) or "criteria" not in data or "options" not in data:
        raise ValueError("the options file must be a JSON object with 'criteria' and 'options'")
    criteria, options = data["criteria"], data["options"]
    if not isinstance(criteria, list) or not isinstance(options, list):
        raise ValueError("'criteria' and 'options' must be lists")
    names, directions, weights = [], [], []
    for entry in criteria:
        if not isinstance(entry, Mapping) or "name" not in entry or "direction" not in entry:
            raise ValueError("each criterion needs 'name' and 'direction'")
        names.append(str(entry["name"]))
        directions.append(str(entry["direction"]).lower())
        weights.append(_as_number(entry.get("weight", 1.0), f"weight of {entry['name']}"))
    option_names, rows = [], []
    for entry in options:
        if not isinstance(entry, Mapping) or "name" not in entry or not isinstance(
            entry.get("values"), Mapping
        ):
            raise ValueError("each option needs 'name' and a 'values' object")
        missing = [name for name in names if name not in entry["values"]]
        if missing:
            raise ValueError(
                f"option {entry['name']!r} has no value for: {', '.join(missing)}"
            )
        option_names.append(str(entry["name"]))
        rows.append(
            [_as_number(entry["values"][name], f"{entry['name']}/{name}") for name in names]
        )
    return DecisionProblem(
        tuple(option_names), tuple(names), tuple(directions), tuple(weights),
        np.array(rows, dtype=float).reshape(len(rows), len(names)),
    )


def _as_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number, got {value!r}")
    return float(value)


def rank_options(problem: DecisionProblem) -> pd.DataFrame:
    """Rank the options with both methods.

    Returns a table sorted by TOPSIS rank with columns ``option``,
    ``weighted_sum_score``, ``weighted_sum_rank``, ``topsis_closeness`` and
    ``topsis_rank``. Tied options share the smaller rank.
    """
    ws = weighted_sum_scores(problem.matrix, problem.weights, problem.directions)
    tc = topsis_scores(problem.matrix, problem.weights, problem.directions)
    table = pd.DataFrame(
        {
            "option": list(problem.options),
            "weighted_sum_score": ws,
            "weighted_sum_rank": rankdata(-ws, method="min").astype(int),
            "topsis_closeness": tc,
            "topsis_rank": rankdata(-tc, method="min").astype(int),
        }
    )
    return table.sort_values("topsis_rank", kind="stable").reset_index(drop=True)
