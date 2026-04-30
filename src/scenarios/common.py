from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from src.fuzzy.inference import build_fuzzy_engine
from src.game.ipd import EpisodeHistory, IteratedPrisonersDilemma
from src.game.payoff import PayoffMatrix
from src.game.state_update import EmotionState, clip01, perturb_emotion_state, sample_initial_emotion_state, update_emotion_state
from src.models.baseline import ClassicalFuzzyDecisionModel, QuantumFuzzyDecisionModel
from src.models.classifier import ClassifierPolicy, TrainedClassifierBundle, train_classifiers
from src.pipeline.build_dataset import build_round_level_dataset
from src.pipeline.simulate import simulate_source_pair_dataset


RoundHook = Callable[[dict[str, object]], dict[str, object]]
METHOD_ORDER = ["classical_fuzzy", "quantum_fuzzy", "quantum_fuzzy_classifier"]


@dataclass
class MethodStack:
    game: IteratedPrisonersDilemma
    classical_model: ClassicalFuzzyDecisionModel
    quantum_model: QuantumFuzzyDecisionModel
    classifier_bundle: TrainedClassifierBundle
    classifier_policy: ClassifierPolicy

    def policies_for_coupling(self, config: Mapping[str, object], coupling_strength: float) -> dict[str, object]:
        quantum_model = build_quantum_model(
            config=config,
            coupling_strength=coupling_strength,
        )
        return {
            "classical_fuzzy": self.classical_model,
            "quantum_fuzzy": quantum_model,
            "quantum_fuzzy_classifier": ClassifierPolicy(self.classifier_bundle, quantum_model),
        }


def prepare_method_stack(config: Mapping[str, object], seed: int) -> MethodStack:
    fuzzy_engine = build_fuzzy_engine(config)
    game = IteratedPrisonersDilemma(PayoffMatrix.from_config(config["ipd"]["payoffs"]))  # type: ignore[index]
    classical_model = ClassicalFuzzyDecisionModel(fuzzy_engine, config["fuzzy"])  # type: ignore[index]
    quantum_model = build_quantum_model(config=config)
    quantum_uncoupled_model = build_quantum_model(config=config, coupling_strength=0.0, use_entanglement=False)

    pair_round_df = simulate_source_pair_dataset(
        "quantum_fuzzy",
        config,
        game,
        classical_model,
        quantum_model,
        quantum_uncoupled_model,
        seed + 101,
    )
    round_level_df = build_round_level_dataset(pair_round_df)
    classifier_bundle = train_classifiers(
        round_level_dataset=round_level_df,
        benchmark_config=config["benchmark"],  # type: ignore[index]
        target_column=str(config["dataset"]["target_column"]),  # type: ignore[index]
    )
    classifier_policy = ClassifierPolicy(classifier_bundle, quantum_model)
    return MethodStack(
        game=game,
        classical_model=classical_model,
        quantum_model=quantum_model,
        classifier_bundle=classifier_bundle,
        classifier_policy=classifier_policy,
    )


def build_quantum_model(
    config: Mapping[str, object],
    coupling_strength: float | None = None,
    use_entanglement: bool | None = None,
) -> QuantumFuzzyDecisionModel:
    fuzzy_engine = build_fuzzy_engine(config)
    quantum_config = copy.deepcopy(config["quantum"])  # type: ignore[index]
    if coupling_strength is not None:
        quantum_config["coupling_strength"] = float(coupling_strength)
    if use_entanglement is not None:
        quantum_config["use_entanglement"] = bool(use_entanglement)
    return QuantumFuzzyDecisionModel(
        fuzzy_engine,
        config["fuzzy"],  # type: ignore[index]
        quantum_config,
    )


def simulate_dynamic_self_play(
    strategy_name: str,
    policy,
    game: IteratedPrisonersDilemma,
    config: Mapping[str, object],
    scenario_name: str,
    scenario_config: Mapping[str, object],
    seed: int,
    *,
    coupling_label: str = "default",
    coupling_strength: float | None = None,
    initial_state_bounds: Mapping[str, list[float] | tuple[float, float]] | None = None,
    pre_decision_hook: RoundHook | None = None,
    action_override_hook: RoundHook | None = None,
    post_update_hook: RoundHook | None = None,
) -> pd.DataFrame:
    simulation_config = config["simulation"]  # type: ignore[index]
    update_config = simulation_config["emotion_update"]  # type: ignore[index]
    bounds = initial_state_bounds or simulation_config["initial_state_bounds"]  # type: ignore[index]
    rounds = int(scenario_config.get("rounds", scenario_config.get("hysteresis_rounds", simulation_config["rounds_per_episode"])))
    episodes = int(scenario_config.get("episodes", simulation_config["self_play_episodes"]))
    rng = np.random.default_rng(seed)

    records: list[dict[str, object]] = []
    for episode_id in range(episodes):
        states = {
            "A": sample_initial_emotion_state(bounds, rng),
            "B": sample_initial_emotion_state(bounds, rng),
        }
        history = EpisodeHistory()
        for round_id in range(rounds):
            base_context = {
                "scenario_name": scenario_name,
                "scenario_config": scenario_config,
                "strategy_name": strategy_name,
                "episode_id": episode_id,
                "round_id": round_id,
                "rng": rng,
                "states": states,
                "history": history,
                "phase": scenario_phase(scenario_name, scenario_config, round_id, rounds),
                "event_markers": [],
                "event_payload": {},
            }
            if pre_decision_hook is not None:
                base_context = _merge_context(base_context, pre_decision_hook(base_context))
                states = base_context.get("states", states)

            snapshot = history.snapshot()
            predictions, policy_aux = predict_policy(policy, states, snapshot, rng)
            base_context["predictions"] = predictions
            base_context["policy_aux"] = policy_aux

            action_a = predictions["A"].action
            action_b = predictions["B"].action
            if action_override_hook is not None:
                action_context = dict(base_context)
                action_context["action_a"] = action_a
                action_context["action_b"] = action_b
                action_context = _merge_context(action_context, action_override_hook(action_context))
                action_a = str(action_context.get("action_a", action_a))
                action_b = str(action_context.get("action_b", action_b))
                base_context = action_context

            payoff_a, payoff_b = game.play_round(action_a, action_b)
            next_history = clone_history(history)
            game.update_history(next_history, action_a, action_b, payoff_a, payoff_b)

            updated_state_a = update_emotion_state(states["A"], action_a, action_b, update_config)
            updated_state_b = update_emotion_state(states["B"], action_b, action_a, update_config)
            post_context = dict(base_context)
            post_context.update(
                {
                    "action_a": action_a,
                    "action_b": action_b,
                    "payoff_a": payoff_a,
                    "payoff_b": payoff_b,
                    "next_history": next_history,
                    "updated_states": {"A": updated_state_a, "B": updated_state_b},
                }
            )
            if post_update_hook is not None:
                post_context = _merge_context(post_context, post_update_hook(post_context))
                updated_state_a = post_context["updated_states"]["A"]  # type: ignore[index]
                updated_state_b = post_context["updated_states"]["B"]  # type: ignore[index]

            recent_joint_actions = list(zip(next_history.action_history["A"][-5:], next_history.action_history["B"][-5:]))
            regime = post_context.get(
                "regime_label",
                estimate_regime(
                    action_a=action_a,
                    action_b=action_b,
                    probability_a=predictions["A"].cooperation_probability,
                    probability_b=predictions["B"].cooperation_probability,
                    recent_joint_actions=recent_joint_actions,
                ),
            )
            records.append(
                serialize_round_record(
                    scenario_name=scenario_name,
                    strategy_name=strategy_name,
                    coupling_label=coupling_label,
                    coupling_strength=coupling_strength,
                    episode_id=episode_id,
                    round_id=round_id,
                    phase=str(base_context["phase"]),
                    event_markers=post_context.get("event_markers", []),
                    event_payload=post_context.get("event_payload", {}),
                    states=states,
                    updated_states={"A": updated_state_a, "B": updated_state_b},
                    predictions=predictions,
                    action_a=action_a,
                    action_b=action_b,
                    payoff_a=payoff_a,
                    payoff_b=payoff_b,
                    history=snapshot,
                    next_history=next_history.snapshot(),
                    regime_label=str(regime),
                    extra_columns={key: value for key, value in post_context.items() if key in {"transition_direction", "intended_regime"}},
                )
            )

            states = {"A": updated_state_a, "B": updated_state_b}
            history = next_history
    return pd.DataFrame(records)


def scenario_phase(scenario_name: str, scenario_config: Mapping[str, object], round_id: int, total_rounds: int) -> str:
    if scenario_name == "betrayal_recovery":
        betrayal_round = int(scenario_config["betrayal_round"])
        if round_id < betrayal_round:
            return "stable_cooperation"
        if round_id == betrayal_round:
            return "betrayal"
        return "recovery"
    if scenario_name == "relational_shocks":
        shock_rounds = {int(spec["round"]) for spec in scenario_config.get("shocks", [])}
        if round_id in shock_rounds:
            return "shock"
        if any(round_id > point for point in shock_rounds):
            return "post_shock"
        return "pre_shock"
    if scenario_name == "emotional_transition":
        return "transition"
    return "dynamic_interaction"


def predict_policy(policy, states, history, rng) -> tuple[dict[str, object], object]:
    if isinstance(policy, ClassicalFuzzyDecisionModel):
        return policy.predict_pair(states, history, stochastic=True, rng=rng), None
    if isinstance(policy, QuantumFuzzyDecisionModel):
        return policy.predict_pair(states, history, stochastic=True, rng=rng)
    if isinstance(policy, ClassifierPolicy):
        return policy.predict_pair(states, history, stochastic=True, rng=rng)
    raise TypeError(f"Unsupported policy type: {type(policy)!r}")


def clone_history(history: EpisodeHistory) -> EpisodeHistory:
    return EpisodeHistory(
        round_index=history.round_index,
        previous_actions=dict(history.previous_actions),
        cumulative_payoff=dict(history.cumulative_payoff),
        mutual_cooperation_count=history.mutual_cooperation_count,
        mutual_defection_count=history.mutual_defection_count,
        strategy_change_count=dict(history.strategy_change_count),
        action_history={agent: list(actions) for agent, actions in history.action_history.items()},
    )


def serialize_round_record(
    *,
    scenario_name: str,
    strategy_name: str,
    coupling_label: str,
    coupling_strength: float | None,
    episode_id: int,
    round_id: int,
    phase: str,
    event_markers,
    event_payload: Mapping[str, object],
    states: Mapping[str, EmotionState],
    updated_states: Mapping[str, EmotionState],
    predictions: Mapping[str, object],
    action_a: str,
    action_b: str,
    payoff_a: float,
    payoff_b: float,
    history: Mapping[str, object],
    next_history: Mapping[str, object],
    regime_label: str,
    extra_columns: Mapping[str, object],
) -> dict[str, object]:
    record = {
        "scenario": scenario_name,
        "strategy": strategy_name,
        "coupling_label": coupling_label,
        "coupling_strength": float(coupling_strength) if coupling_strength is not None else np.nan,
        "episode_id": episode_id,
        "round_id": round_id,
        "phase": phase,
        "event_markers": "|".join(str(marker) for marker in event_markers),
        "regime_label": regime_label,
        "state_a_trust": states["A"].trust,
        "state_a_stress": states["A"].stress,
        "state_a_empathy": states["A"].empathy,
        "state_a_frustration": states["A"].frustration,
        "state_b_trust": states["B"].trust,
        "state_b_stress": states["B"].stress,
        "state_b_empathy": states["B"].empathy,
        "state_b_frustration": states["B"].frustration,
        "next_state_a_trust": updated_states["A"].trust,
        "next_state_a_stress": updated_states["A"].stress,
        "next_state_a_empathy": updated_states["A"].empathy,
        "next_state_a_frustration": updated_states["A"].frustration,
        "next_state_b_trust": updated_states["B"].trust,
        "next_state_b_stress": updated_states["B"].stress,
        "next_state_b_empathy": updated_states["B"].empathy,
        "next_state_b_frustration": updated_states["B"].frustration,
        "probability_a": predictions["A"].cooperation_probability,
        "probability_b": predictions["B"].cooperation_probability,
        "action_a": action_a,
        "action_b": action_b,
        "payoff_a": payoff_a,
        "payoff_b": payoff_b,
        "previous_action_a": history["previous_actions"]["A"],  # type: ignore[index]
        "previous_action_b": history["previous_actions"]["B"],  # type: ignore[index]
        "cumulative_payoff_pre_a": history["cumulative_payoff"]["A"],  # type: ignore[index]
        "cumulative_payoff_pre_b": history["cumulative_payoff"]["B"],  # type: ignore[index]
        "cumulative_payoff_post_a": next_history["cumulative_payoff"]["A"],  # type: ignore[index]
        "cumulative_payoff_post_b": next_history["cumulative_payoff"]["B"],  # type: ignore[index]
        "mutual_cooperation_post": next_history["mutual_cooperation_count"],  # type: ignore[index]
        "mutual_defection_post": next_history["mutual_defection_count"],  # type: ignore[index]
        "mutual_cooperation_flag": float(action_a == "C" and action_b == "C"),
        "mutual_defection_flag": float(action_a == "D" and action_b == "D"),
    }
    for agent_id in ("A", "B"):
        metadata = predictions[agent_id].metadata
        prefix = agent_id.lower()
        record[f"fuzzy_coop_{prefix}"] = float(metadata.get("fuzzy_coop_score", np.nan))
        record[f"fuzzy_conflict_{prefix}"] = float(metadata.get("fuzzy_conflict_score", np.nan))
        record[f"fuzzy_final_{prefix}"] = float(
            metadata.get(
                "fuzzy_final_score",
                np.clip(0.5 * (float(metadata.get("fuzzy_coop_score", 0.5)) + 1.0 - float(metadata.get("fuzzy_conflict_score", 0.5))), 0.0, 1.0),
            )
        )
    record.update(extract_quantum_like_features(predictions))
    for key, value in event_payload.items():
        record[f"event_{key}"] = value
    record.update(extra_columns)
    return record


def extract_quantum_like_features(predictions: Mapping[str, object]) -> dict[str, float]:
    def feature(agent_id: str, key: str, fallback: str) -> float:
        metadata = predictions[agent_id].metadata
        if key in metadata:
            return float(metadata[key])
        if fallback in metadata:
            return float(metadata[fallback])
        return float("nan")

    return {
        "quantum_a_cooperation_active": feature("A", "quantum_local_cooperation", "quantum_feature_1"),
        "quantum_a_conflict_active": feature("A", "quantum_local_conflict", "quantum_feature_2"),
        "quantum_b_cooperation_active": feature("B", "quantum_local_cooperation", "quantum_feature_1"),
        "quantum_b_conflict_active": feature("B", "quantum_local_conflict", "quantum_feature_2"),
        "quantum_joint_cooperation": feature("A", "quantum_joint_cooperation", "quantum_joint_cooperation"),
        "quantum_joint_conflict": feature("A", "quantum_joint_conflict", "quantum_joint_conflict"),
        "quantum_partner_feature_a": feature("A", "quantum_partner_cooperation", "quantum_partner_feature_1"),
        "quantum_partner_feature_b": feature("B", "quantum_partner_cooperation", "quantum_partner_feature_1"),
    }


def apply_linear_drift(state: EmotionState, targets: Mapping[str, float], progress: float, blend: float = 0.35) -> EmotionState:
    return EmotionState(
        trust=clip01((1.0 - blend) * state.trust + blend * linear_schedule(float(targets["trust_start"]), float(targets["trust_end"]), progress)),
        stress=clip01((1.0 - blend) * state.stress + blend * linear_schedule(float(targets["stress_start"]), float(targets["stress_end"]), progress)),
        empathy=clip01((1.0 - blend) * state.empathy + blend * linear_schedule(float(targets["empathy_start"]), float(targets["empathy_end"]), progress)),
        frustration=clip01((1.0 - blend) * state.frustration + blend * linear_schedule(float(targets["frustration_start"]), float(targets["frustration_end"]), progress)),
    )


def shock_state(state: EmotionState, shock_type: str, magnitude: float, rng: np.random.Generator) -> EmotionState:
    if shock_type == "frustration_spike":
        return EmotionState(state.trust, state.stress, state.empathy, clip01(state.frustration + magnitude))
    if shock_type == "trust_drop":
        return EmotionState(clip01(state.trust - magnitude), state.stress, state.empathy, state.frustration)
    if shock_type == "internal_noise":
        return perturb_emotion_state(state, epsilon=float(magnitude), rng=rng)
    return state


def linear_schedule(start: float, end: float, progress: float) -> float:
    bounded = float(np.clip(progress, 0.0, 1.0))
    return float(start + (end - start) * bounded)


def normalize_schedule(schedule: Mapping[str, list[float] | tuple[float, float]]) -> dict[str, float]:
    return {
        "trust_start": float(schedule["trust"][0]),
        "trust_end": float(schedule["trust"][1]),
        "stress_start": float(schedule["stress"][0]),
        "stress_end": float(schedule["stress"][1]),
        "empathy_start": float(schedule["empathy"][0]),
        "empathy_end": float(schedule["empathy"][1]),
        "frustration_start": float(schedule["frustration"][0]),
        "frustration_end": float(schedule["frustration"][1]),
    }


def _merge_context(base: dict[str, object], update: dict[str, object]) -> dict[str, object]:
    merged = dict(base)
    for key, value in update.items():
        if key == "event_markers":
            merged[key] = list(merged.get(key, [])) + list(value)
        elif key == "event_payload":
            payload = dict(merged.get(key, {}))
            payload.update(value)
            merged[key] = payload
        else:
            merged[key] = value
    return merged


def estimate_regime(action_a: str, action_b: str, probability_a: float, probability_b: float, recent_joint_actions) -> str:
    from src.evaluators.relational_metrics import estimate_regime_label

    return estimate_regime_label(
        action_a=action_a,
        action_b=action_b,
        probability_a=probability_a,
        probability_b=probability_b,
        recent_joint_actions=recent_joint_actions,
    )
