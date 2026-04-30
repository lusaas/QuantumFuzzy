from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def estimate_regime_label(
    action_a: str,
    action_b: str,
    probability_a: float,
    probability_b: float,
    recent_joint_actions: Iterable[tuple[str, str]],
) -> str:
    recent = list(recent_joint_actions)
    mutual_cooperation = np.mean([pair == ("C", "C") for pair in recent]) if recent else 0.0
    mutual_defection = np.mean([pair == ("D", "D") for pair in recent]) if recent else 0.0
    disagreement = np.mean([pair[0] != pair[1] for pair in recent]) if recent else 0.0
    mean_probability = 0.5 * (float(probability_a) + float(probability_b))

    if action_a == "C" and action_b == "C" and mutual_cooperation >= 0.60 and mean_probability >= 0.55:
        return "cooperative_stable"
    if action_a == "D" and action_b == "D" and mutual_defection >= 0.55:
        return "persistent_conflict"
    if action_a != action_b and disagreement >= 0.35:
        return "retaliatory"
    if action_a == "C" and action_b == "C" and disagreement >= 0.20:
        return "delayed_recovery"
    return "unstable"


def compute_behavioral_relational_metrics(round_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if round_df.empty:
        empty = pd.DataFrame()
        return empty, empty
    rows: list[dict[str, object]] = []
    for keys, episode_frame in round_df.groupby(["scenario", "strategy", "episode_id"]):
        scenario, strategy, episode_id = keys
        cooperation_rate = float(((episode_frame["action_a"] == "C").mean() + (episode_frame["action_b"] == "C").mean()) / 2.0)
        mutual_cooperation_rate = float(((episode_frame["action_a"] == "C") & (episode_frame["action_b"] == "C")).mean())
        mean_average_payoff = float((episode_frame["payoff_a"].sum() + episode_frame["payoff_b"].sum()) / (2.0 * len(episode_frame)))
        conflict_persistence = float(((episode_frame["action_a"] == "D") & (episode_frame["action_b"] == "D")).mean())
        switching_rate = float(
            (
                episode_frame["action_a"].ne(episode_frame["action_a"].shift(1)).iloc[1:].mean()
                + episode_frame["action_b"].ne(episode_frame["action_b"].shift(1)).iloc[1:].mean()
            )
            / 2.0
        )
        synchronization_rate = float((episode_frame["action_a"] == episode_frame["action_b"]).mean())
        alignment_persistence = float(_longest_run((episode_frame["action_a"] == episode_frame["action_b"]).tolist()) / max(len(episode_frame), 1))
        relational_stability_index = float(
            0.35 * mutual_cooperation_rate
            + 0.25 * synchronization_rate
            + 0.20 * (1.0 - switching_rate)
            + 0.20 * (1.0 - conflict_persistence)
        )
        rows.append(
            {
                "scenario": scenario,
                "strategy": strategy,
                "episode_id": int(episode_id),
                "cooperation_rate": cooperation_rate,
                "mutual_cooperation_rate": mutual_cooperation_rate,
                "mean_average_payoff": mean_average_payoff,
                "conflict_persistence": conflict_persistence,
                "strategy_switching_rate": switching_rate,
                "synchronization_rate": synchronization_rate,
                "alignment_persistence": alignment_persistence,
                "relational_stability_index": relational_stability_index,
            }
        )
    episode_df = pd.DataFrame(rows)
    if episode_df.empty:
        return episode_df, pd.DataFrame()
    summary_df = episode_df.groupby(["scenario", "strategy"], as_index=False).mean(numeric_only=True)
    return episode_df, summary_df


def compute_betrayal_recovery_metrics(
    round_df: pd.DataFrame,
    betrayal_round: int,
    recovery_window: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if round_df.empty:
        empty = pd.DataFrame()
        return empty, empty
    rows: list[dict[str, object]] = []
    for (strategy, episode_id), frame in round_df.groupby(["strategy", "episode_id"]):
        ordered = frame.sort_values("round_id").reset_index(drop=True)
        betrayal_slice = ordered.loc[ordered["round_id"] == betrayal_round]
        if betrayal_slice.empty:
            continue
        betrayal_index = int(betrayal_slice.index[0])
        post = ordered.iloc[betrayal_index + 1 :].reset_index(drop=True)
        cooperative_rounds = post[(post["action_a"] == "C") & (post["action_b"] == "C")]
        recovery_time = int(cooperative_rounds.iloc[0]["round_id"] - betrayal_round) if not cooperative_rounds.empty else np.nan
        collapse_rate = float(post[(post["action_a"] == "D") & (post["action_b"] == "D")].shape[0] / max(len(post), 1))
        permanent_collapse = float(collapse_rate >= 0.70)
        payoff_post = float((post["payoff_a"].sum() + post["payoff_b"].sum()) / max(2 * len(post), 1))
        trust_drop = float(
            (betrayal_slice["state_a_trust"].iloc[0] + betrayal_slice["state_b_trust"].iloc[0])
            - (betrayal_slice["next_state_a_trust"].iloc[0] + betrayal_slice["next_state_b_trust"].iloc[0])
        ) / 2.0
        frustration_rise = float(
            (betrayal_slice["next_state_a_frustration"].iloc[0] + betrayal_slice["next_state_b_frustration"].iloc[0])
            - (betrayal_slice["state_a_frustration"].iloc[0] + betrayal_slice["state_b_frustration"].iloc[0])
        ) / 2.0
        depth = float(
            ordered.iloc[betrayal_index : min(len(ordered), betrayal_index + recovery_window)]["mutual_cooperation_flag"].mean()
        )
        rows.append(
            {
                "scenario": "betrayal_recovery",
                "strategy": strategy,
                "episode_id": int(episode_id),
                "recovery_time": recovery_time,
                "collapse_rate": collapse_rate,
                "permanent_collapse": permanent_collapse,
                "post_betrayal_payoff": payoff_post,
                "trust_drop": trust_drop,
                "frustration_rise": frustration_rise,
                "betrayal_impact_depth": float(1.0 - depth),
                "stabilization_rounds_after_betrayal": _stabilization_after_betrayal(post),
            }
        )
    episode_df = pd.DataFrame(rows)
    if episode_df.empty:
        return episode_df, pd.DataFrame()
    summary_df = episode_df.groupby(["scenario", "strategy"], as_index=False).mean(numeric_only=True)
    return episode_df, summary_df


def compute_coupling_metrics(round_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if round_df.empty:
        empty = pd.DataFrame()
        return empty, empty
    rows: list[dict[str, object]] = []
    for keys, frame in round_df.groupby(["scenario", "strategy", "coupling_label", "episode_id"]):
        _, strategy, coupling_label, episode_id = keys
        mutual_cooperation = float(((frame["action_a"] == "C") & (frame["action_b"] == "C")).mean())
        cascades = float(_count_defection_cascades(frame) / max(len(frame), 1))
        synchronization = float((frame["action_a"] == frame["action_b"]).mean())
        stability = float(1.0 - frame["regime_label"].eq("unstable").mean())
        rows.append(
            {
                "scenario": "coupling_sweep",
                "strategy": strategy,
                "coupling_label": str(coupling_label),
                "episode_id": int(episode_id),
                "mutual_cooperation_rate": mutual_cooperation,
                "defection_cascade_frequency": cascades,
                "synchronization_rate": synchronization,
                "system_stability": stability,
                "mean_average_payoff": float((frame["payoff_a"].sum() + frame["payoff_b"].sum()) / (2.0 * len(frame))),
                "alignment_persistence": float(_longest_run((frame["action_a"] == frame["action_b"]).tolist()) / max(len(frame), 1)),
            }
        )
    episode_df = pd.DataFrame(rows)
    if episode_df.empty:
        return episode_df, pd.DataFrame()
    summary_df = episode_df.groupby(["scenario", "strategy", "coupling_label"], as_index=False).mean(numeric_only=True)
    return episode_df, summary_df


def compute_shock_metrics(round_df: pd.DataFrame, recovery_window: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if round_df.empty:
        empty = pd.DataFrame()
        return empty, empty
    rows: list[dict[str, object]] = []
    for (strategy, episode_id), frame in round_df.groupby(["strategy", "episode_id"]):
        ordered = frame.sort_values("round_id").reset_index(drop=True)
        event_rows = ordered[ordered["event_markers"].str.contains("shock|exogenous", na=False)]
        if event_rows.empty:
            continue
        shock_round = int(event_rows.iloc[0]["round_id"])
        pre = ordered[ordered["round_id"] < shock_round]
        post = ordered[ordered["round_id"] >= shock_round]
        cooperative_pre = float(((pre["action_a"] == "C") & (pre["action_b"] == "C")).mean()) if not pre.empty else 0.0
        cooperative_post = float(((post["action_a"] == "C") & (post["action_b"] == "C")).mean()) if not post.empty else 0.0
        return_rounds = post[(post["action_a"] == "C") & (post["action_b"] == "C")]
        recovery_time = int(return_rounds.iloc[0]["round_id"] - shock_round) if not return_rounds.empty else np.nan
        rows.append(
            {
                "scenario": "relational_shocks",
                "strategy": strategy,
                "episode_id": int(episode_id),
                "resilience_score": float(max(cooperative_post - 0.5 * cooperative_pre, 0.0)),
                "robustness_of_bond": float(1.0 - post["regime_label"].eq("persistent_conflict").mean()),
                "recovery_time": recovery_time,
                "shock_effect_duration": _shock_effect_duration(post, recovery_window),
                "return_to_cooperative_probability": cooperative_post,
                "post_shock_payoff": float((post["payoff_a"].sum() + post["payoff_b"].sum()) / max(2 * len(post), 1)),
                "cooperation_drop": float(max(cooperative_pre - cooperative_post, 0.0)),
            }
        )
    episode_df = pd.DataFrame(rows)
    if episode_df.empty:
        return episode_df, pd.DataFrame()
    summary_df = episode_df.groupby(["scenario", "strategy"], as_index=False).mean(numeric_only=True)
    return episode_df, summary_df


def _count_defection_cascades(frame: pd.DataFrame) -> int:
    cascade_count = 0
    run_length = 0
    for is_conflict in ((frame["action_a"] == "D") & (frame["action_b"] == "D")).tolist():
        if is_conflict:
            run_length += 1
        else:
            if run_length >= 2:
                cascade_count += 1
            run_length = 0
    if run_length >= 2:
        cascade_count += 1
    return cascade_count


def _longest_run(values: list[bool]) -> int:
    best = 0
    current = 0
    for value in values:
        if value:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def _stabilization_after_betrayal(post_frame: pd.DataFrame) -> float:
    if post_frame.empty:
        return float("nan")
    for index in range(2, len(post_frame)):
        window = post_frame.iloc[index - 2 : index + 1]
        if ((window["action_a"] == "C") & (window["action_b"] == "C")).all():
            return float(window.iloc[-1]["round_id"] - post_frame.iloc[0]["round_id"] + 1)
    return float(len(post_frame))


def _shock_effect_duration(post_frame: pd.DataFrame, recovery_window: int) -> float:
    if post_frame.empty:
        return float("nan")
    impacted = post_frame.head(recovery_window)
    cooperative = ((impacted["action_a"] == "C") & (impacted["action_b"] == "C")).tolist()
    for index, value in enumerate(cooperative):
        if value:
            return float(index)
    return float(len(impacted))
