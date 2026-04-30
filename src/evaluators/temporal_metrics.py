from __future__ import annotations

import numpy as np
import pandas as pd


def compute_transition_metrics(
    round_df: pd.DataFrame,
    ambiguous_band: tuple[float, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if round_df.empty:
        empty = pd.DataFrame()
        return empty, empty
    lower, upper = float(ambiguous_band[0]), float(ambiguous_band[1])
    rows: list[dict[str, object]] = []
    group_columns = ["scenario", "strategy", "episode_id"]
    if "transition_direction" in round_df.columns:
        group_columns = ["scenario", "strategy", "transition_direction", "episode_id"]

    for keys, frame in round_df.groupby(group_columns):
        ordered = frame.sort_values("round_id").reset_index(drop=True)
        mean_probability = ordered[["probability_a", "probability_b"]].mean(axis=1)
        action_cooperation = ((ordered["action_a"] == "C") & (ordered["action_b"] == "C")).astype(float)
        transition_point = _first_transition_round(mean_probability)
        smoothness = _transition_smoothness(mean_probability.to_numpy())
        ambiguous_zone = float(((mean_probability >= lower) & (mean_probability <= upper)).mean())
        dwell_time = _dominant_regime_dwell_time(ordered["regime_label"].tolist())
        local_before = float(action_cooperation.iloc[: max(transition_point, 1)].mean()) if len(ordered) else float("nan")
        local_after = float(action_cooperation.iloc[transition_point:].mean()) if len(ordered) else float("nan")
        row = {
            "scenario": str(keys[0]),
            "strategy": str(keys[1]),
            "episode_id": int(keys[-1]),
            "transition_point": float(transition_point),
            "transition_smoothness": smoothness,
            "ambiguous_zone_width": ambiguous_zone,
            "regime_dwell_time": dwell_time,
            "stability_before_transition": local_before,
            "stability_after_transition": local_after,
        }
        if len(keys) == 4:
            row["transition_direction"] = str(keys[2])
        rows.append(row)

    episode_df = pd.DataFrame(rows)
    if episode_df.empty:
        return episode_df, pd.DataFrame()
    if "transition_direction" in episode_df.columns:
        summary_df = episode_df.groupby(["scenario", "strategy", "transition_direction"], as_index=False).mean(numeric_only=True)
        summary_df = _attach_hysteresis(summary_df)
    else:
        summary_df = episode_df.groupby(["scenario", "strategy"], as_index=False).mean(numeric_only=True)
        summary_df["hysteresis_index"] = np.nan
    return episode_df, summary_df


def compute_regime_transition_matrix(round_df: pd.DataFrame) -> pd.DataFrame:
    if round_df.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for (scenario, strategy), frame in round_df.groupby(["scenario", "strategy"]):
        ordered = frame.sort_values(["episode_id", "round_id"])
        transitions: dict[tuple[str, str], int] = {}
        for _, episode_frame in ordered.groupby("episode_id"):
            labels = episode_frame["regime_label"].tolist()
            for first, second in zip(labels, labels[1:]):
                transitions[(first, second)] = transitions.get((first, second), 0) + 1
        total = max(sum(transitions.values()), 1)
        for (source, target), count in transitions.items():
            rows.append(
                {
                    "scenario": scenario,
                    "strategy": strategy,
                    "source_regime": source,
                    "target_regime": target,
                    "probability": float(count / total),
                }
            )
    return pd.DataFrame(rows)


def _first_transition_round(probabilities: pd.Series) -> int:
    mask = probabilities < 0.5
    if not bool(mask.any()):
        return len(probabilities)
    return int(mask.idxmax())


def _transition_smoothness(probabilities: np.ndarray) -> float:
    if len(probabilities) <= 1:
        return float("nan")
    gradient = np.abs(np.diff(probabilities))
    return float(1.0 / (1.0 + np.mean(gradient)))


def _dominant_regime_dwell_time(regimes: list[str]) -> float:
    if not regimes:
        return float("nan")
    current = 1
    best = 1
    for first, second in zip(regimes, regimes[1:]):
        if first == second:
            current += 1
            best = max(best, current)
        else:
            current = 1
    return float(best)


def _attach_hysteresis(summary_df: pd.DataFrame) -> pd.DataFrame:
    if summary_df.empty:
        return summary_df
    pivot = summary_df.pivot(index=["scenario", "strategy"], columns="transition_direction", values="transition_point")
    hysteresis = (pivot.get("reverse") - pivot.get("forward")).rename("hysteresis_index")
    merged = summary_df.merge(hysteresis.reset_index(), on=["scenario", "strategy"], how="left")
    return merged
