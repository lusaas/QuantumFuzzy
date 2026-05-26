from __future__ import annotations

import numpy as np
import pandas as pd


def compute_payoff_sensitivity_metrics(
    results_df: pd.DataFrame,
    payoff_column: str = "payoff_matrix",
    metric_columns: list[str] | None = None,
) -> pd.DataFrame:
    if results_df.empty:
        return pd.DataFrame()
    if metric_columns is None:
        metric_columns = ["cooperation_rate", "mean_payoff", "recovery_time", "relational_stability"]
    rows = []
    for (strategy, matrix_name), group in results_df.groupby(["strategy", payoff_column]):
        row = {"strategy": str(strategy), "payoff_matrix": str(matrix_name)}
        for col in metric_columns:
            if col in group.columns:
                row[f"mean_{col}"] = float(group[col].mean())
                row[f"std_{col}"] = float(group[col].std())
        rows.append(row)
    return pd.DataFrame(rows)


def compute_incentive_robustness(
    sensitivity_df: pd.DataFrame,
    reference_matrix: str = "standard",
    metric: str = "mean_cooperation_rate",
) -> pd.DataFrame:
    if sensitivity_df.empty:
        return pd.DataFrame()
    reference = sensitivity_df[sensitivity_df["payoff_matrix"] == reference_matrix].set_index("strategy")
    all_matrices = sensitivity_df["payoff_matrix"].unique()
    rows = []
    for strategy in sensitivity_df["strategy"].unique():
        if strategy not in reference.index:
            continue
        reference_value = reference.loc[strategy, metric]
        variations = []
        for matrix_name in all_matrices:
            if matrix_name == reference_matrix:
                continue
            matrix_row = sensitivity_df[
                (sensitivity_df["strategy"] == strategy) & (sensitivity_df["payoff_matrix"] == matrix_name)
            ]
            if not matrix_row.empty and metric in matrix_row.columns:
                variation = float(reference_value - matrix_row[metric].iloc[0])
                variations.append(abs(variation))
        rows.append(
            {
                "strategy": str(strategy),
                "reference_matrix": reference_matrix,
                "metric": metric,
                "reference_value": float(reference_value),
                "mean_absolute_variation": float(np.mean(variations)) if variations else 0.0,
                "max_variation": float(np.max(variations)) if variations else 0.0,
                "robustness_score": float(1.0 / (1.0 + np.mean(variations))) if variations else 1.0,
            }
        )
    return pd.DataFrame(rows)


def compute_strategy_rankings(
    sensitivity_df: pd.DataFrame,
    metric: str,
    matrices: list[str] | None = None,
) -> pd.DataFrame:
    if sensitivity_df.empty:
        return pd.DataFrame()
    if matrices is None:
        matrices = sensitivity_df["payoff_matrix"].unique().tolist()
    rows = []
    for matrix_name in matrices:
        matrix_data = sensitivity_df[sensitivity_df["payoff_matrix"] == matrix_name].copy()
        if matrix_data.empty or metric not in matrix_data.columns:
            continue
        matrix_data = matrix_data.sort_values(metric, ascending=False).reset_index(drop=True)
        for rank, (_, row) in enumerate(matrix_data.iterrows(), start=1):
            rows.append(
                {
                    "payoff_matrix": str(matrix_name),
                    "rank": rank,
                    "strategy": str(row["strategy"]),
                    f"{metric}_value": float(row[metric]),
                }
            )
    return pd.DataFrame(rows)


def compute_cross_matrix_summary(results_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    if results_df.empty:
        return pd.DataFrame()
    strategies = results_df["strategy"].unique()
    matrices = results_df["payoff_matrix"].unique()
    rows = []
    for strategy in strategies:
        strategy_data = results_df[results_df["strategy"] == strategy]
        row = {"strategy": str(strategy)}
        values = []
        for matrix_name in matrices:
            matrix_row = strategy_data[strategy_data["payoff_matrix"] == matrix_name]
            if not matrix_row.empty and metric in matrix_row.columns:
                values.append(float(matrix_row[metric].iloc[0]))
                row[f"mean_{matrix_name}"] = float(matrix_row[metric].iloc[0])
            else:
                values.append(0.0)
                row[f"mean_{matrix_name}"] = 0.0
        row["overall_mean"] = float(np.mean(values))
        row["overall_std"] = float(np.std(values))
        row["range"] = float(max(values) - min(values)) if values else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def compute_payoff_regret(
    results_df: pd.DataFrame,
    cooperation_metric: str = "cooperation_rate",
) -> pd.DataFrame:
    if results_df.empty:
        return pd.DataFrame()
    matrices = results_df["payoff_matrix"].unique()
    rows = []
    for matrix_name in matrices:
        matrix_data = results_df[results_df["payoff_matrix"] == matrix_name]
        if matrix_data.empty or cooperation_metric not in matrix_data.columns:
            continue
        best_value = float(matrix_data[cooperation_metric].max())
        for _, row in matrix_data.iterrows():
            regret = float(best_value - row[cooperation_metric])
            rows.append(
                {
                    "payoff_matrix": str(matrix_name),
                    "strategy": str(row["strategy"]),
                    f"{cooperation_metric}_value": float(row[cooperation_metric]),
                    "regret": regret,
                }
            )
    return pd.DataFrame(rows)