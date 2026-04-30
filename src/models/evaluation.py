from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from src.game.payoff import action_to_numeric


def predictive_metrics(y_true: Iterable[int], y_pred: Iterable[int], y_proba: Iterable[float]) -> dict[str, float]:
    y_true_array = np.asarray(list(y_true), dtype=int)
    y_pred_array = np.asarray(list(y_pred), dtype=int)
    y_proba_array = np.asarray(list(y_proba), dtype=float)
    metrics = {
        "accuracy": float(accuracy_score(y_true_array, y_pred_array)),
        "precision": float(precision_score(y_true_array, y_pred_array, zero_division=0)),
        "recall": float(recall_score(y_true_array, y_pred_array, zero_division=0)),
        "f1": float(f1_score(y_true_array, y_pred_array, zero_division=0)),
    }
    metrics["roc_auc"] = float(roc_auc_score(y_true_array, y_proba_array)) if len(np.unique(y_true_array)) > 1 else float("nan")
    return metrics


def evaluate_dataset_predictions(
    dataframe: pd.DataFrame,
    dataset_label: str,
    include_classifier: bool = False,
) -> pd.DataFrame:
    y_true = dataframe["current_action"].map(action_to_numeric)
    rows = []
    strategy_specs = [
        ("classical_fuzzy", "classical_cooperation_probability", "classical_predicted_action"),
        ("quantum_fuzzy", "quantum_cooperation_probability", "quantum_predicted_action"),
        ("quantum_fuzzy_uncoupled", "quantum_uncoupled_cooperation_probability", "quantum_uncoupled_predicted_action"),
    ]
    if include_classifier:
        strategy_specs.append(("quantum_fuzzy_classifier", "classifier_probability", "classifier_prediction"))

    for strategy_name, probability_column, action_column in strategy_specs:
        if probability_column not in dataframe.columns or action_column not in dataframe.columns:
            continue
        metrics = predictive_metrics(
            y_true=y_true,
            y_pred=dataframe[action_column].map(action_to_numeric),
            y_proba=dataframe[probability_column],
        )
        rows.append({"evaluation_dataset": dataset_label, "strategy": strategy_name, **metrics})
    return pd.DataFrame(rows)


def compute_behavioral_metrics(
    self_play_rounds: pd.DataFrame,
    stabilization_window: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    episode_rows: list[dict[str, float | str]] = []
    for (strategy, episode_id), episode_frame in self_play_rounds.groupby(["strategy", "episode_id"]):
        joint_actions = list(zip(episode_frame["action_a"], episode_frame["action_b"]))
        cooperation_rate = float(
            (
                (episode_frame["action_a"] == "C").mean()
                + (episode_frame["action_b"] == "C").mean()
            )
            / 2.0
        )
        average_payoff = float(
            (episode_frame["payoff_a"].sum() + episode_frame["payoff_b"].sum()) / (2.0 * len(episode_frame))
        )
        strategy_changes = float(
            (
                episode_frame["strategy_change_a"].max() + episode_frame["strategy_change_b"].max()
            )
            / 2.0
        )
        stabilization_time = float(_time_to_stabilization(joint_actions, stabilization_window))
        persistent_conflict = float(((episode_frame["action_a"] == "D") & (episode_frame["action_b"] == "D")).mean())
        episode_rows.append(
            {
                "strategy": str(strategy),
                "episode_id": int(episode_id),
                "cooperation_rate": cooperation_rate,
                "average_payoff": average_payoff,
                "strategy_changes": strategy_changes,
                "stabilization_time": stabilization_time,
                "persistent_conflict_frequency": persistent_conflict,
            }
        )

    episode_df = pd.DataFrame(episode_rows)
    summary_df = (
        episode_df.groupby("strategy", as_index=False)[
            [
                "cooperation_rate",
                "average_payoff",
                "strategy_changes",
                "stabilization_time",
                "persistent_conflict_frequency",
            ]
        ]
        .mean()
        .rename(columns={"average_payoff": "mean_average_payoff"})
    )
    return episode_df, summary_df


def compute_separability(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
    label_column: str,
    strategy: str,
    evaluation_dataset: str,
) -> dict[str, float | str]:
    feature_matrix = dataframe[feature_columns].to_numpy(dtype=float)
    labels = dataframe[label_column].map(action_to_numeric).to_numpy(dtype=int)
    class_zero = feature_matrix[labels == 0]
    class_one = feature_matrix[labels == 1]
    if len(class_zero) == 0 or len(class_one) == 0:
        fisher_ratio = float("nan")
    else:
        mean_distance = float(np.linalg.norm(class_zero.mean(axis=0) - class_one.mean(axis=0)))
        within = float(class_zero.var(axis=0).sum() + class_one.var(axis=0).sum())
        fisher_ratio = mean_distance**2 / within if within > 0 else float("nan")
    return {
        "evaluation_dataset": evaluation_dataset,
        "strategy": strategy,
        "fisher_separability": fisher_ratio,
    }


def summarize_costs(cost_records: Mapping[str, Mapping[str, float]]) -> pd.DataFrame:
    rows = []
    baseline_time = float(cost_records["classical_fuzzy"]["total_seconds"])
    baseline_memory = max(float(cost_records["classical_fuzzy"].get("peak_python_memory_mb", 0.0)), 1e-9)
    for strategy, metrics in cost_records.items():
        row = {"strategy": strategy, **metrics}
        row["relative_time_cost_vs_classical"] = float(metrics.get("total_seconds", 0.0)) / baseline_time if baseline_time else float("nan")
        row["relative_memory_cost_vs_classical"] = float(metrics.get("peak_python_memory_mb", 0.0)) / baseline_memory
        rows.append(row)
    return pd.DataFrame(rows)


def _time_to_stabilization(joint_actions: list[tuple[str, str]], window: int) -> int:
    if len(joint_actions) < window:
        return len(joint_actions)
    for index in range(window - 1, len(joint_actions)):
        window_slice = joint_actions[index - window + 1 : index + 1]
        if len(set(window_slice)) == 1:
            return index + 1
    return len(joint_actions)
