from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from src.game.payoff import COOPERATE, DEFECT


@dataclass
class EmotionState:
    trust: float
    stress: float
    empathy: float
    frustration: float

    def as_dict(self) -> dict[str, float]:
        return {
            "trust": float(self.trust),
            "stress": float(self.stress),
            "empathy": float(self.empathy),
            "frustration": float(self.frustration),
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, float]) -> "EmotionState":
        return cls(
            trust=float(values["trust"]),
            stress=float(values["stress"]),
            empathy=float(values["empathy"]),
            frustration=float(values["frustration"]),
        )


def clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def sample_initial_emotion_state(
    bounds: Mapping[str, tuple[float, float] | list[float]],
    rng: np.random.Generator,
) -> EmotionState:
    values = {
        name: float(rng.uniform(float(interval[0]), float(interval[1])))
        for name, interval in bounds.items()
    }
    return EmotionState.from_dict(values)


def interaction_flags(self_action: str, other_action: str) -> dict[str, float]:
    mutual_cooperation = float(self_action == COOPERATE and other_action == COOPERATE)
    mutual_defection = float(self_action == DEFECT and other_action == DEFECT)
    betrayal = float(self_action == COOPERATE and other_action == DEFECT)
    self_defection = float(self_action == DEFECT)
    other_defection = float(other_action == DEFECT)
    reciprocity = float(self_action == other_action == COOPERATE)
    hostility = float(other_action == DEFECT)
    return {
        "mutual_cooperation": mutual_cooperation,
        "mutual_defection": mutual_defection,
        "betrayal": betrayal,
        "self_defection": self_defection,
        "other_defection": other_defection,
        "reciprocity": reciprocity,
        "hostility": hostility,
        "conflict": mutual_defection,
    }


def update_emotion_state(
    state: EmotionState,
    self_action: str,
    other_action: str,
    update_config: Mapping[str, float],
) -> EmotionState:
    flags = interaction_flags(self_action, other_action)
    trust = clip01(
        state.trust
        + float(update_config["trust_mutual_cooperation"]) * flags["mutual_cooperation"]
        - float(update_config["trust_betrayal_penalty"]) * flags["betrayal"]
        - float(update_config["trust_conflict_penalty"]) * flags["conflict"]
    )
    frustration = clip01(
        state.frustration
        + float(update_config["frustration_betrayal"]) * flags["betrayal"]
        + float(update_config["frustration_conflict"]) * flags["conflict"]
        - float(update_config["frustration_relief"]) * flags["mutual_cooperation"]
    )
    stress = clip01(
        state.stress
        + float(update_config["stress_conflict"]) * flags["conflict"]
        + float(update_config["stress_defection"]) * flags["other_defection"]
        - float(update_config["stress_relief"]) * flags["mutual_cooperation"]
    )
    empathy = clip01(
        state.empathy
        + float(update_config["empathy_reciprocity"]) * flags["reciprocity"]
        + float(update_config["empathy_recovery"]) * flags["mutual_cooperation"]
        - float(update_config["empathy_hostility"]) * flags["hostility"]
    )
    return EmotionState(trust=trust, stress=stress, empathy=empathy, frustration=frustration)


def perturb_emotion_state(
    state: EmotionState,
    epsilon: float,
    rng: np.random.Generator,
) -> EmotionState:
    noise = rng.uniform(-epsilon, epsilon, size=4)
    values = np.clip(np.array(list(state.as_dict().values())) + noise, 0.0, 1.0)
    return EmotionState(
        trust=float(values[0]),
        stress=float(values[1]),
        empathy=float(values[2]),
        frustration=float(values[3]),
    )
