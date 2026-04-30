from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


def _clip_membership(values: np.ndarray | float) -> np.ndarray | float:
    return np.clip(values, 0.0, 1.0)


@dataclass(frozen=True)
class MembershipFunction:
    kind: str
    params: tuple[float, ...]

    def __call__(self, x: np.ndarray | float) -> np.ndarray | float:
        values = np.asarray(x, dtype=float)
        if self.kind == "triangular":
            result = triangular(values, *self.params)
        elif self.kind == "trapezoidal":
            result = trapezoidal(values, *self.params)
        else:
            raise ValueError(f"Unsupported membership type: {self.kind}")
        if np.isscalar(x):
            return float(np.asarray(result))
        return result

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> "MembershipFunction":
        kind = str(config["type"])
        params = tuple(float(value) for value in config["params"])  # type: ignore[index]
        return cls(kind=kind, params=params)


def triangular(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    y = np.zeros_like(x, dtype=float)
    if a == b:
        y = np.where(x <= b, 1.0, y)
        descending = np.where((x > b) & (x < c), (c - x) / (c - b), 0.0)
        y = np.maximum(y, descending)
        return _clip_membership(y)
    if b == c:
        ascending = np.where((x > a) & (x < b), (x - a) / (b - a), 0.0)
        y = np.maximum(y, ascending)
        y = np.where(x >= b, 1.0, y)
        return _clip_membership(y)

    ascending = np.where((x > a) & (x < b), (x - a) / (b - a), 0.0)
    descending = np.where((x >= b) & (x < c), (c - x) / (c - b), 0.0)
    y = np.maximum(ascending, descending)
    y = np.where(x == b, 1.0, y)
    return _clip_membership(y)


def trapezoidal(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    y = np.zeros_like(x, dtype=float)
    if a == b:
        y = np.where(x <= c, 1.0, y)
    else:
        rising = np.where((x > a) & (x < b), (x - a) / (b - a), 0.0)
        y = np.maximum(y, rising)
        y = np.where((x >= b) & (x <= c), 1.0, y)

    if c == d:
        y = np.where(x >= b, 1.0, y)
    else:
        falling = np.where((x > c) & (x < d), (d - x) / (d - c), 0.0)
        y = np.maximum(y, falling)
        y = np.where((x >= b) & (x <= c), 1.0, y)

    return _clip_membership(y)


@dataclass
class FuzzyVariable:
    name: str
    terms: dict[str, MembershipFunction]
    universe: np.ndarray

    def fuzzify(self, value: float) -> dict[str, float]:
        return {term_name: float(function(value)) for term_name, function in self.terms.items()}


@dataclass
class MembershipRepository:
    variables: dict[str, FuzzyVariable]

    @classmethod
    def from_config(
        cls,
        variable_config: Mapping[str, Mapping[str, Mapping[str, object]]],
        resolution: int = 201,
    ) -> "MembershipRepository":
        universe = np.linspace(0.0, 1.0, resolution)
        variables: dict[str, FuzzyVariable] = {}
        for variable_name, term_map in variable_config.items():
            terms = {
                term_name: MembershipFunction.from_config(term_config)
                for term_name, term_config in term_map.items()
            }
            variables[variable_name] = FuzzyVariable(
                name=variable_name,
                terms=terms,
                universe=universe,
            )
        return cls(variables=variables)

    def fuzzify_state(self, values: Mapping[str, float]) -> dict[str, dict[str, float]]:
        return {
            variable_name: variable.fuzzify(float(values[variable_name]))
            for variable_name, variable in self.variables.items()
        }
