from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from src.fuzzy.membership import MembershipFunction, MembershipRepository
from src.fuzzy.rules import FuzzyRule, default_fuzzy_rules


@dataclass
class FuzzyInferenceResult:
    fuzzified_inputs: dict[str, dict[str, float]]
    rule_activations: dict[str, float]
    cooperation_score: float
    conflict_score: float
    final_score: float
    dominant_terms: dict[str, str]


class MamdaniFuzzyInferenceEngine:
    def __init__(
        self,
        repository: MembershipRepository,
        output_config: Mapping[str, Mapping[str, object]],
        rules: list[FuzzyRule] | None = None,
        resolution: int = 201,
    ) -> None:
        self.repository = repository
        self.rules = rules or default_fuzzy_rules()
        self.output_universe = np.linspace(0.0, 1.0, resolution)
        self.output_memberships = {
            term_name: MembershipFunction.from_config(term_config)
            for term_name, term_config in output_config.items()
        }

    def infer(self, values: Mapping[str, float]) -> FuzzyInferenceResult:
        fuzzified = self.repository.fuzzify_state(values)
        cooperation_aggregate = np.zeros_like(self.output_universe)
        conflict_aggregate = np.zeros_like(self.output_universe)
        activations: dict[str, float] = {}

        for rule in self.rules:
            activation = min(fuzzified[variable][term] for variable, term in rule.antecedents)
            activations[rule.label] = float(activation)
            output_curve = np.minimum(
                activation,
                self.output_memberships[rule.consequent_term](self.output_universe),
            )
            if rule.consequent_channel == "cooperation":
                cooperation_aggregate = np.maximum(cooperation_aggregate, output_curve)
            else:
                conflict_aggregate = np.maximum(conflict_aggregate, output_curve)

        cooperation_score = self._defuzzify(cooperation_aggregate, default=0.5)
        conflict_score = self._defuzzify(conflict_aggregate, default=0.5)
        final_score = float(np.clip(0.5 + 0.5 * (cooperation_score - conflict_score), 0.0, 1.0))
        dominant_terms = {
            variable_name: max(term_scores, key=term_scores.get)
            for variable_name, term_scores in fuzzified.items()
        }
        return FuzzyInferenceResult(
            fuzzified_inputs=fuzzified,
            rule_activations=activations,
            cooperation_score=cooperation_score,
            conflict_score=conflict_score,
            final_score=final_score,
            dominant_terms=dominant_terms,
        )

    def _defuzzify(self, aggregated: np.ndarray, default: float = 0.5) -> float:
        denominator = float(np.sum(aggregated))
        if denominator <= 1e-12:
            return default
        numerator = float(np.sum(self.output_universe * aggregated))
        return numerator / denominator


def build_fuzzy_engine(config: Mapping[str, object]) -> MamdaniFuzzyInferenceEngine:
    fuzzy_config = config["fuzzy"]  # type: ignore[index]
    repository = MembershipRepository.from_config(
        fuzzy_config["variables"],  # type: ignore[index]
        resolution=int(fuzzy_config["output_resolution"]),  # type: ignore[index]
    )
    return MamdaniFuzzyInferenceEngine(
        repository=repository,
        output_config=fuzzy_config["output_memberships"],  # type: ignore[index]
        resolution=int(fuzzy_config["output_resolution"]),  # type: ignore[index]
    )
