from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from src.fuzzy.inference import FuzzyInferenceResult, MamdaniFuzzyInferenceEngine
from src.game.payoff import COOPERATE, DEFECT
from src.quantum.encoding import QuantumAgentEncoding, QuantumEncodingResult, QuantumFuzzyEncoder


def sigmoid(value: float) -> float:
    return float(1.0 / (1.0 + np.exp(-value)))


def other_agent(agent_id: str) -> str:
    return "B" if agent_id == "A" else "A"


def decide_action(
    probability: float,
    threshold: float,
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
) -> str:
    if stochastic:
        if rng is None:
            raise ValueError("An RNG is required for stochastic decisions.")
        return COOPERATE if float(rng.random()) < probability else DEFECT
    return COOPERATE if probability >= threshold else DEFECT


def history_signal(history: Mapping[str, object], agent_id: str) -> float:
    previous_actions = history["previous_actions"]  # type: ignore[index]
    cumulative_payoff = history["cumulative_payoff"]  # type: ignore[index]
    self_previous = previous_actions[agent_id]
    other_previous = previous_actions[other_agent(agent_id)]
    rounds = max(int(history["round_index"]), 1)  # type: ignore[index]
    mutual_balance = (
        int(history["mutual_cooperation_count"]) - int(history["mutual_defection_count"])  # type: ignore[index]
    ) / rounds
    payoff_gap = (float(cumulative_payoff[agent_id]) - float(cumulative_payoff[other_agent(agent_id)])) / rounds

    signal = 0.0
    if other_previous == COOPERATE:
        signal += 0.55
    elif other_previous == DEFECT:
        signal -= 0.65
    if self_previous == COOPERATE:
        signal += 0.10
    elif self_previous == DEFECT:
        signal -= 0.05
    signal += 0.75 * mutual_balance
    signal += 0.20 * payoff_gap
    return signal


@dataclass
class DecisionOutput:
    cooperation_probability: float
    action: str
    metadata: dict[str, object]


class ClassicalFuzzyDecisionModel:
    def __init__(
        self,
        engine: MamdaniFuzzyInferenceEngine,
        fuzzy_config: Mapping[str, object],
    ) -> None:
        self.engine = engine
        self.threshold = float(fuzzy_config["threshold"])
        self.history_weight = float(fuzzy_config["history_weight"])

    def predict_pair(
        self,
        states: Mapping[str, object],
        history: Mapping[str, object],
        stochastic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> dict[str, DecisionOutput]:
        predictions: dict[str, DecisionOutput] = {}
        for agent_id, state in states.items():
            inference = self.engine.infer(state.as_dict())
            signal = history_signal(history, agent_id)
            logit = 4.0 * (inference.final_score - self.threshold) + self.history_weight * signal
            probability = float(np.clip(sigmoid(logit), 0.0, 1.0))
            action = decide_action(probability, threshold=self.threshold, stochastic=stochastic, rng=rng)
            predictions[agent_id] = DecisionOutput(
                cooperation_probability=probability,
                action=action,
                metadata=_common_metadata(inference),
            )
        return predictions


class QuantumFuzzyDecisionModel:
    def __init__(
        self,
        engine: MamdaniFuzzyInferenceEngine,
        fuzzy_config: Mapping[str, object],
        quantum_config: Mapping[str, object],
    ) -> None:
        self.engine = engine
        self.threshold = float(fuzzy_config["threshold"])
        self.quantum_config = quantum_config
        self.encoder = QuantumFuzzyEncoder(quantum_config)

    def predict_pair(
        self,
        states: Mapping[str, object],
        history: Mapping[str, object],
        stochastic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[dict[str, DecisionOutput], QuantumEncodingResult]:
        fuzzy_results = {
            agent_id: self.engine.infer(state.as_dict()) for agent_id, state in states.items()
        }
        encoding_result = self.encoder.encode_pair(
            agent_a=self._to_quantum_agent_encoding(fuzzy_results["A"]),
            agent_b=self._to_quantum_agent_encoding(fuzzy_results["B"]),
        )
        measurements = encoding_result.measurements
        local = measurements.local_active_probabilities
        joint = measurements.joint_probabilities

        predictions: dict[str, DecisionOutput] = {}
        for agent_id in ("A", "B"):
            inference = fuzzy_results[agent_id]
            if agent_id == "A":
                own_coop = local["a_cooperation_active"]
                own_conflict = local["a_conflict_active"]
                partner_coop = local["b_cooperation_active"]
                partner_conflict = local["b_conflict_active"]
            else:
                own_coop = local["b_cooperation_active"]
                own_conflict = local["b_conflict_active"]
                partner_coop = local["a_cooperation_active"]
                partner_conflict = local["a_conflict_active"]

            raw_score = (
                float(self.quantum_config["local_weight"]) * (own_coop - own_conflict)
                + float(self.quantum_config["partner_weight"]) * (partner_coop - partner_conflict)
                + float(self.quantum_config["joint_weight"]) * (joint["joint_cooperation"] - joint["joint_conflict"])
                + 0.70 * (inference.final_score - 0.5)
                + float(self.quantum_config["history_weight"]) * history_signal(history, agent_id)
            )
            probability = float(np.clip(sigmoid(raw_score), 0.0, 1.0))
            action = decide_action(probability, threshold=self.threshold, stochastic=stochastic, rng=rng)
            metadata = _common_metadata(inference)
            metadata.update(
                {
                    "quantum_local_cooperation": own_coop,
                    "quantum_local_conflict": own_conflict,
                    "quantum_partner_cooperation": partner_coop,
                    "quantum_partner_conflict": partner_conflict,
                    "quantum_joint_cooperation": joint["joint_cooperation"],
                    "quantum_joint_conflict": joint["joint_conflict"],
                }
            )
            predictions[agent_id] = DecisionOutput(
                cooperation_probability=probability,
                action=action,
                metadata=metadata,
            )
        return predictions, encoding_result

    def _to_quantum_agent_encoding(self, inference: FuzzyInferenceResult) -> QuantumAgentEncoding:
        cooperation_tendency = float(
            np.clip(0.65 * inference.cooperation_score + 0.35 * inference.final_score, 0.0, 1.0)
        )
        conflict_tendency = float(
            np.clip(0.65 * inference.conflict_score + 0.35 * (1.0 - inference.final_score), 0.0, 1.0)
        )
        return QuantumAgentEncoding(
            cooperation_tendency=cooperation_tendency,
            conflict_tendency=conflict_tendency,
        )


def _common_metadata(inference: FuzzyInferenceResult) -> dict[str, object]:
    return {
        "fuzzy_coop_score": inference.cooperation_score,
        "fuzzy_conflict_score": inference.conflict_score,
        "fuzzy_final_score": inference.final_score,
        "dominant_trust": inference.dominant_terms["trust"],
        "dominant_stress": inference.dominant_terms["stress"],
        "dominant_empathy": inference.dominant_terms["empathy"],
        "dominant_frustration": inference.dominant_terms["frustration"],
    }


class FuzzyOnlyDecisionModel:
    def __init__(
        self,
        engine: MamdaniFuzzyInferenceEngine,
        fuzzy_config: Mapping[str, object],
    ) -> None:
        self.engine = engine
        self.threshold = float(fuzzy_config.get("threshold", 0.5))
        self.history_weight = float(fuzzy_config.get("history_weight", 0.0))

    def predict_pair(
        self,
        states: Mapping[str, object],
        history: Mapping[str, object],
        stochastic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> dict[str, DecisionOutput]:
        predictions: dict[str, DecisionOutput] = {}
        for agent_id, state in states.items():
            inference = self.engine.infer(state.as_dict())
            signal = history_signal(history, agent_id) if self.history_weight > 0.0 else 0.0
            logit = 4.0 * (inference.final_score - self.threshold) + self.history_weight * signal
            probability = float(np.clip(sigmoid(logit), 0.0, 1.0))
            action = decide_action(probability, threshold=self.threshold, stochastic=stochastic, rng=rng)
            predictions[agent_id] = DecisionOutput(
                cooperation_probability=probability,
                action=action,
                metadata=_common_metadata(inference),
            )
        return predictions


class QuantumMaxDecisionModel:
    def __init__(
        self,
        engine: MamdaniFuzzyInferenceEngine,
        fuzzy_config: Mapping[str, object],
        quantum_config: Mapping[str, object],
    ) -> None:
        self.engine = engine
        self.threshold = float(fuzzy_config.get("threshold", 0.5))
        self.quantum_config = quantum_config
        self.encoder = QuantumFuzzyEncoder(quantum_config)

    def predict_pair(
        self,
        states: Mapping[str, object],
        history: Mapping[str, object],
        stochastic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[dict[str, DecisionOutput], QuantumEncodingResult]:
        fuzzy_results = {
            agent_id: self.engine.infer(state.as_dict()) for agent_id, state in states.items()
        }
        encoding_result = self.encoder.encode_pair(
            agent_a=self._to_quantum_agent_encoding(fuzzy_results["A"]),
            agent_b=self._to_quantum_agent_encoding(fuzzy_results["B"]),
        )
        measurements = encoding_result.measurements
        local = measurements.local_active_probabilities
        joint = measurements.joint_probabilities

        predictions: dict[str, DecisionOutput] = {}
        for agent_id in ("A", "B"):
            inference = fuzzy_results[agent_id]
            if agent_id == "A":
                own_coop = local["a_cooperation_active"]
                own_conflict = local["a_conflict_active"]
                partner_coop = local["b_cooperation_active"]
                partner_conflict = local["b_conflict_active"]
            else:
                own_coop = local["b_cooperation_active"]
                own_conflict = local["b_conflict_active"]
                partner_coop = local["a_cooperation_active"]
                partner_conflict = local["a_conflict_active"]

            raw_score = (
                float(self.quantum_config["local_weight"]) * (own_coop - own_conflict)
                + float(self.quantum_config["partner_weight"]) * (partner_coop - partner_conflict)
                + float(self.quantum_config["joint_weight"]) * (joint["joint_cooperation"] - joint["joint_conflict"])
                + 0.70 * (inference.final_score - 0.5)
                + float(self.quantum_config["history_weight"]) * history_signal(history, agent_id)
            )
            probability = float(np.clip(sigmoid(raw_score), 0.0, 1.0))
            action = decide_action(probability, threshold=self.threshold, stochastic=stochastic, rng=rng)
            metadata = _common_metadata(inference)
            metadata.update(
                {
                    "quantum_local_cooperation": own_coop,
                    "quantum_local_conflict": own_conflict,
                    "quantum_partner_cooperation": partner_coop,
                    "quantum_partner_conflict": partner_conflict,
                    "quantum_joint_cooperation": joint["joint_cooperation"],
                    "quantum_joint_conflict": joint["joint_conflict"],
                }
            )
            predictions[agent_id] = DecisionOutput(
                cooperation_probability=probability,
                action=action,
                metadata=metadata,
            )
        return predictions, encoding_result

    def _to_quantum_agent_encoding(self, inference: FuzzyInferenceResult) -> QuantumAgentEncoding:
        cooperation_tendency = float(
            np.clip(0.65 * inference.cooperation_score + 0.35 * inference.final_score, 0.0, 1.0)
        )
        conflict_tendency = float(
            np.clip(0.65 * inference.conflict_score + 0.35 * (1.0 - inference.final_score), 0.0, 1.0)
        )
        return QuantumAgentEncoding(
            cooperation_tendency=cooperation_tendency,
            conflict_tendency=conflict_tendency,
        )
