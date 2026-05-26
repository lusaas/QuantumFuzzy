from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from src.game.ipd import EpisodeHistory, IteratedPrisonersDilemma
from src.game.state_update import EmotionState, perturb_emotion_state, sample_initial_emotion_state, update_emotion_state
from src.models.baseline import (
    ClassicalFuzzyDecisionModel,
    QuantumFuzzyDecisionModel,
    FuzzyOnlyDecisionModel,
    QuantumMaxDecisionModel,
    decide_action,
)
from src.models.classifier import ClassifierPolicy


def simulate_source_pair_dataset(
    source_strategy: str,
    config: Mapping[str, object],
    game: IteratedPrisonersDilemma,
    classical_model: ClassicalFuzzyDecisionModel,
    quantum_model: QuantumFuzzyDecisionModel,
    quantum_uncoupled_model: QuantumFuzzyDecisionModel,
    seed: int,
) -> pd.DataFrame:
    simulation_config = config["simulation"]  # type: ignore[index]
    update_config = simulation_config["emotion_update"]  # type: ignore[index]
    rng = np.random.default_rng(seed)

    records: list[dict[str, object]] = []
    for episode_id in range(int(simulation_config["episodes"])):
        states = {
            "A": sample_initial_emotion_state(simulation_config["initial_state_bounds"], rng),
            "B": sample_initial_emotion_state(simulation_config["initial_state_bounds"], rng),
        }
        history = EpisodeHistory()

        for round_id in range(int(simulation_config["rounds_per_episode"])):
            pre_history = history.snapshot()
            classical_predictions = classical_model.predict_pair(states, pre_history, stochastic=False, rng=rng)
            quantum_predictions, quantum_encoding = quantum_model.predict_pair(
                states,
                pre_history,
                stochastic=False,
                rng=rng,
            )
            quantum_uncoupled_predictions, quantum_uncoupled_encoding = quantum_uncoupled_model.predict_pair(
                states,
                pre_history,
                stochastic=False,
                rng=rng,
            )

            source_predictions = _source_predictions(
                source_strategy=source_strategy,
                classical_predictions=classical_predictions,
                quantum_predictions=quantum_predictions,
                quantum_uncoupled_predictions=quantum_uncoupled_predictions,
            )
            threshold = _source_threshold(
                source_strategy=source_strategy,
                classical_model=classical_model,
                quantum_model=quantum_model,
                quantum_uncoupled_model=quantum_uncoupled_model,
            )
            action_a = decide_action(
                source_predictions["A"].cooperation_probability,
                threshold=threshold,
                stochastic=True,
                rng=rng,
            )
            action_b = decide_action(
                source_predictions["B"].cooperation_probability,
                threshold=threshold,
                stochastic=True,
                rng=rng,
            )

            payoff_a, payoff_b = game.play_round(action_a, action_b)
            history_after = EpisodeHistory(
                round_index=history.round_index,
                previous_actions=dict(history.previous_actions),
                cumulative_payoff=dict(history.cumulative_payoff),
                mutual_cooperation_count=history.mutual_cooperation_count,
                mutual_defection_count=history.mutual_defection_count,
                strategy_change_count=dict(history.strategy_change_count),
                action_history={agent: list(actions) for agent, actions in history.action_history.items()},
            )
            game.update_history(history_after, action_a, action_b, payoff_a, payoff_b)

            updated_state_a = update_emotion_state(states["A"], action_a, action_b, update_config)
            updated_state_b = update_emotion_state(states["B"], action_b, action_a, update_config)

            record = {
                "source_strategy": source_strategy,
                "episode_id": episode_id,
                "round_id": round_id,
                "state_a_trust": states["A"].trust,
                "state_a_stress": states["A"].stress,
                "state_a_empathy": states["A"].empathy,
                "state_a_frustration": states["A"].frustration,
                "state_b_trust": states["B"].trust,
                "state_b_stress": states["B"].stress,
                "state_b_empathy": states["B"].empathy,
                "state_b_frustration": states["B"].frustration,
                "next_state_a_trust": updated_state_a.trust,
                "next_state_a_stress": updated_state_a.stress,
                "next_state_a_empathy": updated_state_a.empathy,
                "next_state_a_frustration": updated_state_a.frustration,
                "next_state_b_trust": updated_state_b.trust,
                "next_state_b_stress": updated_state_b.stress,
                "next_state_b_empathy": updated_state_b.empathy,
                "next_state_b_frustration": updated_state_b.frustration,
                "previous_action_a": pre_history["previous_actions"]["A"],
                "previous_action_b": pre_history["previous_actions"]["B"],
                "cumulative_payoff_pre_a": pre_history["cumulative_payoff"]["A"],
                "cumulative_payoff_pre_b": pre_history["cumulative_payoff"]["B"],
                "cumulative_payoff_post_a": history_after.cumulative_payoff["A"],
                "cumulative_payoff_post_b": history_after.cumulative_payoff["B"],
                "mutual_cooperation_pre": pre_history["mutual_cooperation_count"],
                "mutual_defection_pre": pre_history["mutual_defection_count"],
                "mutual_cooperation_post": history_after.mutual_cooperation_count,
                "mutual_defection_post": history_after.mutual_defection_count,
                "strategy_change_post_a": history_after.strategy_change_count["A"],
                "strategy_change_post_b": history_after.strategy_change_count["B"],
                "source_cooperation_probability_a": source_predictions["A"].cooperation_probability,
                "source_cooperation_probability_b": source_predictions["B"].cooperation_probability,
                "source_predicted_action_a": source_predictions["A"].action,
                "source_predicted_action_b": source_predictions["B"].action,
                "actual_action_a": action_a,
                "actual_action_b": action_b,
                "payoff_a": payoff_a,
                "payoff_b": payoff_b,
            }
            record.update(_serialize_decision_outputs("classical", classical_predictions))
            record.update(_serialize_quantum_outputs("quantum", quantum_predictions, quantum_encoding))
            record.update(
                _serialize_quantum_outputs(
                    "quantum_uncoupled",
                    quantum_uncoupled_predictions,
                    quantum_uncoupled_encoding,
                )
            )
            records.append(record)

            states["A"] = updated_state_a
            states["B"] = updated_state_b
            history = history_after

    return pd.DataFrame(records)


def simulate_policy_self_play(
    strategy_name: str,
    policy,
    config: Mapping[str, object],
    game: IteratedPrisonersDilemma,
    seed: int,
) -> pd.DataFrame:
    simulation_config = config["simulation"]  # type: ignore[index]
    update_config = simulation_config["emotion_update"]  # type: ignore[index]
    rng = np.random.default_rng(seed)

    records: list[dict[str, object]] = []
    for episode_id in range(int(simulation_config["self_play_episodes"])):
        states = {
            "A": sample_initial_emotion_state(simulation_config["initial_state_bounds"], rng),
            "B": sample_initial_emotion_state(simulation_config["initial_state_bounds"], rng),
        }
        history = EpisodeHistory()
        for round_id in range(int(simulation_config["self_play_rounds"])):
            snapshot = history.snapshot()
            predictions = _predict_with_policy(policy, states, snapshot, stochastic=True, rng=rng)
            action_a = predictions["A"].action
            action_b = predictions["B"].action
            payoff_a, payoff_b = game.play_round(action_a, action_b)

            game.update_history(history, action_a, action_b, payoff_a, payoff_b)
            records.append(
                {
                    "strategy": strategy_name,
                    "episode_id": episode_id,
                    "round_id": round_id,
                    "action_a": action_a,
                    "action_b": action_b,
                    "probability_a": predictions["A"].cooperation_probability,
                    "probability_b": predictions["B"].cooperation_probability,
                    "payoff_a": payoff_a,
                    "payoff_b": payoff_b,
                    "strategy_change_a": history.strategy_change_count["A"],
                    "strategy_change_b": history.strategy_change_count["B"],
                }
            )

            states["A"] = update_emotion_state(states["A"], action_a, action_b, update_config)
            states["B"] = update_emotion_state(states["B"], action_b, action_a, update_config)
    return pd.DataFrame(records)


def run_sensitivity_analysis(
    pair_round_df: pd.DataFrame,
    classical_model: ClassicalFuzzyDecisionModel,
    quantum_model: QuantumFuzzyDecisionModel,
    quantum_uncoupled_model: QuantumFuzzyDecisionModel,
    classifier_policy: ClassifierPolicy,
    config: Mapping[str, object],
    seed: int,
) -> pd.DataFrame:
    benchmark_config = config["benchmark"]  # type: ignore[index]
    sensitivity_config = benchmark_config["sensitivity"]  # type: ignore[index]
    sample_size = min(int(sensitivity_config["samples"]), len(pair_round_df))
    if sample_size == 0:
        return pd.DataFrame(columns=["strategy", "epsilon", "mean_probability_shift", "action_flip_rate"])

    sample = pair_round_df.sample(n=sample_size, random_state=seed)
    rng = np.random.default_rng(seed + 17)
    rows: list[dict[str, float | str]] = []

    for epsilon in sensitivity_config["epsilons"]:  # type: ignore[index]
        for strategy_name in (
            "classical_fuzzy",
            "quantum_fuzzy",
            "quantum_fuzzy_uncoupled",
            "quantum_fuzzy_classifier",
        ):
            probability_shifts = []
            action_flips = []
            for _, pair_row in sample.iterrows():
                states = states_from_pair_row(pair_row)
                history = history_from_pair_row(pair_row)
                perturbed_states = {
                    "A": perturb_emotion_state(states["A"], float(epsilon), rng),
                    "B": perturb_emotion_state(states["B"], float(epsilon), rng),
                }
                original_predictions = _predict_named_strategy(
                    strategy_name,
                    classical_model,
                    quantum_model,
                    quantum_uncoupled_model,
                    classifier_policy,
                    states,
                    history,
                    rng,
                )
                perturbed_predictions = _predict_named_strategy(
                    strategy_name,
                    classical_model,
                    quantum_model,
                    quantum_uncoupled_model,
                    classifier_policy,
                    perturbed_states,
                    history,
                    rng,
                )
                for agent_id in ("A", "B"):
                    probability_shifts.append(
                        abs(
                            original_predictions[agent_id].cooperation_probability
                            - perturbed_predictions[agent_id].cooperation_probability
                        )
                    )
                    action_flips.append(float(original_predictions[agent_id].action != perturbed_predictions[agent_id].action))
            rows.append(
                {
                    "strategy": strategy_name,
                    "epsilon": float(epsilon),
                    "mean_probability_shift": float(np.mean(probability_shifts)),
                    "action_flip_rate": float(np.mean(action_flips)),
                }
            )
    return pd.DataFrame(rows)


def states_from_pair_row(pair_row: pd.Series) -> dict[str, EmotionState]:
    return {
        "A": EmotionState(
            trust=float(pair_row["state_a_trust"]),
            stress=float(pair_row["state_a_stress"]),
            empathy=float(pair_row["state_a_empathy"]),
            frustration=float(pair_row["state_a_frustration"]),
        ),
        "B": EmotionState(
            trust=float(pair_row["state_b_trust"]),
            stress=float(pair_row["state_b_stress"]),
            empathy=float(pair_row["state_b_empathy"]),
            frustration=float(pair_row["state_b_frustration"]),
        ),
    }


def history_from_pair_row(pair_row: pd.Series) -> dict[str, object]:
    return {
        "round_index": int(pair_row["round_id"]),
        "previous_actions": {"A": pair_row["previous_action_a"], "B": pair_row["previous_action_b"]},
        "cumulative_payoff": {
            "A": float(pair_row["cumulative_payoff_pre_a"]),
            "B": float(pair_row["cumulative_payoff_pre_b"]),
        },
        "mutual_cooperation_count": int(pair_row["mutual_cooperation_pre"]),
        "mutual_defection_count": int(pair_row["mutual_defection_pre"]),
        "strategy_change_count": {"A": 0, "B": 0},
    }


def _predict_named_strategy(
    strategy_name: str,
    classical_model: ClassicalFuzzyDecisionModel,
    quantum_model: QuantumFuzzyDecisionModel,
    quantum_uncoupled_model: QuantumFuzzyDecisionModel,
    classifier_policy: ClassifierPolicy,
    states,
    history,
    rng,
):
    if strategy_name == "classical_fuzzy":
        return classical_model.predict_pair(states, history, stochastic=False, rng=rng)
    if strategy_name == "quantum_fuzzy":
        return quantum_model.predict_pair(states, history, stochastic=False, rng=rng)[0]
    if strategy_name == "quantum_fuzzy_uncoupled":
        return quantum_uncoupled_model.predict_pair(states, history, stochastic=False, rng=rng)[0]
    return classifier_policy.predict_pair(states, history, stochastic=False, rng=rng)[0]


def _predict_with_policy(policy, states, history, stochastic: bool, rng):
    if isinstance(policy, ClassicalFuzzyDecisionModel):
        return policy.predict_pair(states, history, stochastic=stochastic, rng=rng)
    if isinstance(policy, QuantumFuzzyDecisionModel):
        return policy.predict_pair(states, history, stochastic=stochastic, rng=rng)[0]
    if isinstance(policy, ClassifierPolicy):
        return policy.predict_pair(states, history, stochastic=stochastic, rng=rng)[0]
    raise TypeError(f"Unsupported policy type: {type(policy)!r}")


def _serialize_decision_outputs(prefix: str, predictions: Mapping[str, object]) -> dict[str, object]:
    return {
        f"{prefix}_probability_a": predictions["A"].cooperation_probability,
        f"{prefix}_probability_b": predictions["B"].cooperation_probability,
        f"{prefix}_action_a": predictions["A"].action,
        f"{prefix}_action_b": predictions["B"].action,
        f"{prefix}_fuzzy_coop_a": predictions["A"].metadata["fuzzy_coop_score"],
        f"{prefix}_fuzzy_conflict_a": predictions["A"].metadata["fuzzy_conflict_score"],
        f"{prefix}_fuzzy_final_a": predictions["A"].metadata["fuzzy_final_score"],
        f"{prefix}_fuzzy_coop_b": predictions["B"].metadata["fuzzy_coop_score"],
        f"{prefix}_fuzzy_conflict_b": predictions["B"].metadata["fuzzy_conflict_score"],
        f"{prefix}_fuzzy_final_b": predictions["B"].metadata["fuzzy_final_score"],
    }


def _serialize_quantum_outputs(prefix: str, predictions: Mapping[str, object], encoding_result) -> dict[str, object]:
    measurements = encoding_result.measurements
    local = measurements.local_active_probabilities
    joint = measurements.joint_probabilities
    z_expectations = measurements.z_expectations
    payload = _serialize_decision_outputs(prefix, predictions)
    payload.update(
        {
            f"{prefix}_a_cooperation_active": local["a_cooperation_active"],
            f"{prefix}_a_conflict_active": local["a_conflict_active"],
            f"{prefix}_b_cooperation_active": local["b_cooperation_active"],
            f"{prefix}_b_conflict_active": local["b_conflict_active"],
            f"{prefix}_joint_cooperation": joint["joint_cooperation"],
            f"{prefix}_joint_conflict": joint["joint_conflict"],
            f"{prefix}_z_a_cooperation": z_expectations["z_a_cooperation"],
            f"{prefix}_z_a_conflict": z_expectations["z_a_conflict"],
            f"{prefix}_z_b_cooperation": z_expectations["z_b_cooperation"],
            f"{prefix}_z_b_conflict": z_expectations["z_b_conflict"],
        }
    )
    return payload


def _source_predictions(
    source_strategy: str,
    classical_predictions,
    quantum_predictions,
    quantum_uncoupled_predictions,
):
    strategy_map = {
        "classical_fuzzy": classical_predictions,
        "quantum_fuzzy": quantum_predictions,
        "quantum_fuzzy_uncoupled": quantum_uncoupled_predictions,
    }
    return strategy_map[source_strategy]


def simulate_payoff_sweep(
    strategy_name: str,
    policy,
    config: Mapping[str, object],
    game: IteratedPrisonersDilemma,
    seed: int,
    payoff_matrix_name: str = "standard",
) -> pd.DataFrame:
    extension_config = config.get("extension", config)
    sim_section = extension_config.get("simulation", {})
    update_config = sim_section.get("emotion_update", {})
    rng = np.random.default_rng(seed)

    records: list[dict[str, object]] = []
    episodes = int(sim_section.get("self_play_episodes", 80))
    rounds = int(sim_section.get("self_play_rounds", 50))
    state_bounds = sim_section.get("initial_state_bounds", {
        "trust": [0.25, 0.85],
        "stress": [0.15, 0.75],
        "empathy": [0.25, 0.85],
        "frustration": [0.10, 0.65],
    })

    for episode_id in range(episodes):
        states = {
            "A": sample_initial_emotion_state(state_bounds, rng),
            "B": sample_initial_emotion_state(state_bounds, rng),
        }
        history = EpisodeHistory()
        for round_id in range(rounds):
            snapshot = history.snapshot()
            predictions, encoding_result = _predict_with_policy_extended(
                policy, states, snapshot, stochastic=True, rng=rng
            )
            action_a = predictions["A"].action
            action_b = predictions["B"].action
            payoff_a, payoff_b = game.play_round(action_a, action_b)

            game.update_history(history, action_a, action_b, payoff_a, payoff_b)
            records.append(
                {
                    "strategy": strategy_name,
                    "payoff_matrix": payoff_matrix_name,
                    "episode_id": episode_id,
                    "round_id": round_id,
                    "action_a": action_a,
                    "action_b": action_b,
                    "probability_a": predictions["A"].cooperation_probability,
                    "probability_b": predictions["B"].cooperation_probability,
                    "payoff_a": payoff_a,
                    "payoff_b": payoff_b,
                    "strategy_change_a": history.strategy_change_count["A"],
                    "strategy_change_b": history.strategy_change_count["B"],
                    "state_a_trust": states["A"].trust,
                    "state_a_stress": states["A"].stress,
                    "state_a_empathy": states["A"].empathy,
                    "state_a_frustration": states["A"].frustration,
                    "state_b_trust": states["B"].trust,
                    "state_b_stress": states["B"].stress,
                    "state_b_empathy": states["B"].empathy,
                    "state_b_frustration": states["B"].frustration,
                }
            )

            states["A"] = update_emotion_state(states["A"], action_a, action_b, update_config)
            states["B"] = update_emotion_state(states["B"], action_b, action_a, update_config)
    return pd.DataFrame(records)


def _predict_with_policy_extended(policy, states, history, stochastic: bool, rng):
    from src.models.classifier import ClassifierPolicy
    if isinstance(policy, ClassicalFuzzyDecisionModel):
        return policy.predict_pair(states, history, stochastic=stochastic, rng=rng), None
    if isinstance(policy, QuantumFuzzyDecisionModel):
        return policy.predict_pair(states, history, stochastic=stochastic, rng=rng)
    if isinstance(policy, FuzzyOnlyDecisionModel):
        return policy.predict_pair(states, history, stochastic=stochastic, rng=rng), None
    if isinstance(policy, QuantumMaxDecisionModel):
        return policy.predict_pair(states, history, stochastic=stochastic, rng=rng)
    if isinstance(policy, ClassifierPolicy):
        return policy.predict_pair(states, history, stochastic=stochastic, rng=rng)
    raise TypeError(f"Unsupported policy type: {type(policy)!r}")


def _source_predictions(
    source_strategy: str,
    classical_predictions,
    quantum_predictions,
    quantum_uncoupled_predictions,
):
    strategy_map = {
        "classical_fuzzy": classical_predictions,
        "quantum_fuzzy": quantum_predictions,
        "quantum_fuzzy_uncoupled": quantum_uncoupled_predictions,
    }
    return strategy_map[source_strategy]


def _source_threshold(
    source_strategy: str,
    classical_model: ClassicalFuzzyDecisionModel,
    quantum_model: QuantumFuzzyDecisionModel,
    quantum_uncoupled_model: QuantumFuzzyDecisionModel,
) -> float:
    strategy_thresholds = {
        "classical_fuzzy": classical_model.threshold,
        "quantum_fuzzy": quantum_model.threshold,
        "quantum_fuzzy_uncoupled": quantum_uncoupled_model.threshold,
    }
    return float(strategy_thresholds[source_strategy])
