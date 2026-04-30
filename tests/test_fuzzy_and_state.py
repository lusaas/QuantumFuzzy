from __future__ import annotations

from src.fuzzy.inference import build_fuzzy_engine
from src.game.payoff import COOPERATE, DEFECT
from src.game.state_update import EmotionState, update_emotion_state
from src.utils.io import load_experiment_config


def test_fuzzy_engine_prefers_cooperation_for_positive_emotions() -> None:
    config = load_experiment_config("config")
    engine = build_fuzzy_engine(config)

    positive = engine.infer(
        {"trust": 0.9, "stress": 0.1, "empathy": 0.9, "frustration": 0.1}
    )
    negative = engine.infer(
        {"trust": 0.1, "stress": 0.9, "empathy": 0.1, "frustration": 0.9}
    )

    assert positive.final_score > 0.6
    assert negative.final_score < 0.4
    assert positive.final_score > negative.final_score


def test_state_update_reflects_cooperation_and_betrayal() -> None:
    config = load_experiment_config("config")
    update_config = config["simulation"]["emotion_update"]
    initial = EmotionState(trust=0.5, stress=0.5, empathy=0.5, frustration=0.3)

    cooperative = update_emotion_state(initial, COOPERATE, COOPERATE, update_config)
    betrayed = update_emotion_state(initial, COOPERATE, DEFECT, update_config)

    assert cooperative.trust > initial.trust
    assert cooperative.stress < initial.stress
    assert cooperative.frustration < initial.frustration
    assert betrayed.trust < initial.trust
    assert betrayed.frustration > initial.frustration
    assert betrayed.empathy < initial.empathy
