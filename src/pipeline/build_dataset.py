from __future__ import annotations

import pandas as pd

from src.game.payoff import action_to_numeric


def build_round_level_dataset(pair_round_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, pair_row in pair_round_df.iterrows():
        for agent_id in ("A", "B"):
            if agent_id == "A":
                state_prefix = "state_a"
                next_state_prefix = "next_state_a"
                other_id = "B"
                payoff = pair_row["payoff_a"]
                source_probability = pair_row["source_cooperation_probability_a"]
                source_action = pair_row["actual_action_a"]
                previous_action_self = pair_row["previous_action_a"]
                previous_action_other = pair_row["previous_action_b"]
                cumulative_payoff_pre = pair_row["cumulative_payoff_pre_a"]
                cumulative_payoff_post = pair_row["cumulative_payoff_post_a"]
                classical_probability = pair_row["classical_probability_a"]
                classical_action = pair_row["classical_action_a"]
                classical_fuzzy_coop = pair_row["classical_fuzzy_coop_a"]
                classical_fuzzy_conflict = pair_row["classical_fuzzy_conflict_a"]
                quantum_probability = pair_row["quantum_probability_a"]
                quantum_action = pair_row["quantum_action_a"]
                quantum_uncoupled_probability = pair_row["quantum_uncoupled_probability_a"]
                quantum_uncoupled_action = pair_row["quantum_uncoupled_action_a"]
                quantum_feature_1 = pair_row["quantum_a_cooperation_active"]
                quantum_feature_2 = pair_row["quantum_a_conflict_active"]
                quantum_partner_feature_1 = pair_row["quantum_b_cooperation_active"]
                quantum_partner_feature_2 = pair_row["quantum_b_conflict_active"]
                quantum_uncoupled_feature_1 = pair_row["quantum_uncoupled_a_cooperation_active"]
                quantum_uncoupled_feature_2 = pair_row["quantum_uncoupled_a_conflict_active"]
                quantum_uncoupled_partner_feature_1 = pair_row["quantum_uncoupled_b_cooperation_active"]
                quantum_uncoupled_partner_feature_2 = pair_row["quantum_uncoupled_b_conflict_active"]
            else:
                state_prefix = "state_b"
                next_state_prefix = "next_state_b"
                other_id = "A"
                payoff = pair_row["payoff_b"]
                source_probability = pair_row["source_cooperation_probability_b"]
                source_action = pair_row["actual_action_b"]
                previous_action_self = pair_row["previous_action_b"]
                previous_action_other = pair_row["previous_action_a"]
                cumulative_payoff_pre = pair_row["cumulative_payoff_pre_b"]
                cumulative_payoff_post = pair_row["cumulative_payoff_post_b"]
                classical_probability = pair_row["classical_probability_b"]
                classical_action = pair_row["classical_action_b"]
                classical_fuzzy_coop = pair_row["classical_fuzzy_coop_b"]
                classical_fuzzy_conflict = pair_row["classical_fuzzy_conflict_b"]
                quantum_probability = pair_row["quantum_probability_b"]
                quantum_action = pair_row["quantum_action_b"]
                quantum_uncoupled_probability = pair_row["quantum_uncoupled_probability_b"]
                quantum_uncoupled_action = pair_row["quantum_uncoupled_action_b"]
                quantum_feature_1 = pair_row["quantum_b_cooperation_active"]
                quantum_feature_2 = pair_row["quantum_b_conflict_active"]
                quantum_partner_feature_1 = pair_row["quantum_a_cooperation_active"]
                quantum_partner_feature_2 = pair_row["quantum_a_conflict_active"]
                quantum_uncoupled_feature_1 = pair_row["quantum_uncoupled_b_cooperation_active"]
                quantum_uncoupled_feature_2 = pair_row["quantum_uncoupled_b_conflict_active"]
                quantum_uncoupled_partner_feature_1 = pair_row["quantum_uncoupled_a_cooperation_active"]
                quantum_uncoupled_partner_feature_2 = pair_row["quantum_uncoupled_a_conflict_active"]

            rows.append(
                {
                    "source_strategy": str(pair_row["source_strategy"]),
                    "episode_id": int(pair_row["episode_id"]),
                    "round_id": int(pair_row["round_id"]),
                    "agent_id": agent_id,
                    "other_agent_id": other_id,
                    "trust": float(pair_row[f"{state_prefix}_trust"]),
                    "stress": float(pair_row[f"{state_prefix}_stress"]),
                    "empathy": float(pair_row[f"{state_prefix}_empathy"]),
                    "frustration": float(pair_row[f"{state_prefix}_frustration"]),
                    "updated_trust": float(pair_row[f"{next_state_prefix}_trust"]),
                    "updated_stress": float(pair_row[f"{next_state_prefix}_stress"]),
                    "updated_empathy": float(pair_row[f"{next_state_prefix}_empathy"]),
                    "updated_frustration": float(pair_row[f"{next_state_prefix}_frustration"]),
                    "fuzzy_coop_score": float(classical_fuzzy_coop),
                    "fuzzy_conflict_score": float(classical_fuzzy_conflict),
                    "quantum_feature_1": float(quantum_feature_1),
                    "quantum_feature_2": float(quantum_feature_2),
                    "quantum_partner_feature_1": float(quantum_partner_feature_1),
                    "quantum_partner_feature_2": float(quantum_partner_feature_2),
                    "quantum_joint_cooperation": float(pair_row["quantum_joint_cooperation"]),
                    "quantum_joint_conflict": float(pair_row["quantum_joint_conflict"]),
                    "quantum_uncoupled_feature_1": float(quantum_uncoupled_feature_1),
                    "quantum_uncoupled_feature_2": float(quantum_uncoupled_feature_2),
                    "quantum_uncoupled_partner_feature_1": float(quantum_uncoupled_partner_feature_1),
                    "quantum_uncoupled_partner_feature_2": float(quantum_uncoupled_partner_feature_2),
                    "quantum_uncoupled_joint_cooperation": float(pair_row["quantum_uncoupled_joint_cooperation"]),
                    "quantum_uncoupled_joint_conflict": float(pair_row["quantum_uncoupled_joint_conflict"]),
                    "previous_action_self": previous_action_self,
                    "previous_action_other": previous_action_other,
                    "previous_action_self_numeric": action_to_numeric(previous_action_self),
                    "previous_action_other_numeric": action_to_numeric(previous_action_other),
                    "cumulative_payoff": float(cumulative_payoff_pre),
                    "cumulative_payoff_after_round": float(cumulative_payoff_post),
                    "mutual_cooperation_count": int(pair_row["mutual_cooperation_pre"]),
                    "mutual_defection_count": int(pair_row["mutual_defection_pre"]),
                    "mutual_cooperation_count_after_round": int(pair_row["mutual_cooperation_post"]),
                    "mutual_defection_count_after_round": int(pair_row["mutual_defection_post"]),
                    "cooperation_probability": float(source_probability),
                    "current_action": source_action,
                    "payoff": float(payoff),
                    "round_progress": int(pair_row["round_id"]),
                    "classical_cooperation_probability": float(classical_probability),
                    "classical_predicted_action": classical_action,
                    "quantum_cooperation_probability": float(quantum_probability),
                    "quantum_predicted_action": quantum_action,
                    "quantum_uncoupled_cooperation_probability": float(quantum_uncoupled_probability),
                    "quantum_uncoupled_predicted_action": quantum_uncoupled_action,
                }
            )

    round_df = pd.DataFrame(rows).sort_values(["source_strategy", "episode_id", "agent_id", "round_id"]).reset_index(drop=True)
    round_df["next_action"] = round_df.groupby(["source_strategy", "episode_id", "agent_id"])["current_action"].shift(-1)
    round_df["current_action_numeric"] = round_df["current_action"].map(action_to_numeric)
    round_df["final_episode_outcome"] = round_df.groupby(
        ["source_strategy", "episode_id", "agent_id"]
    )["current_action"].transform(_episode_outcome)
    return round_df


def build_episode_level_dataset(round_level_df: pd.DataFrame) -> pd.DataFrame:
    grouped = round_level_df.groupby(["source_strategy", "episode_id", "agent_id"], as_index=False)
    episode_df = grouped.agg(
        cooperation_rate=("current_action_numeric", "mean"),
        total_payoff=("payoff", "sum"),
        average_source_probability=("cooperation_probability", "mean"),
        avg_classical_probability=("classical_cooperation_probability", "mean"),
        avg_quantum_probability=("quantum_cooperation_probability", "mean"),
        avg_quantum_uncoupled_probability=("quantum_uncoupled_cooperation_probability", "mean"),
        avg_fuzzy_coop_score=("fuzzy_coop_score", "mean"),
        avg_fuzzy_conflict_score=("fuzzy_conflict_score", "mean"),
        avg_trust=("trust", "mean"),
        avg_stress=("stress", "mean"),
        avg_empathy=("empathy", "mean"),
        avg_frustration=("frustration", "mean"),
        final_episode_outcome=("final_episode_outcome", "last"),
        mutual_cooperation_count=("mutual_cooperation_count_after_round", "max"),
        mutual_defection_count=("mutual_defection_count_after_round", "max"),
    )
    return episode_df


def _episode_outcome(actions: pd.Series) -> str:
    mean_value = float(actions.map(action_to_numeric).mean())
    if mean_value >= 0.66:
        return "cooperative"
    if mean_value <= 0.33:
        return "defective"
    return "mixed"
