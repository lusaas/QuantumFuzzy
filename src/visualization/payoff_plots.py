from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_payoff_sensitivity_heatmap(
    sensitivity_df: pd.DataFrame,
    output_path: str | Path,
    metric: str = "mean_cooperation_rate",
    dpi: int = 160,
) -> None:
    if sensitivity_df.empty:
        return
    pivot_data = sensitivity_df.pivot(index="strategy", columns="payoff_matrix", values=metric)
    pivot_data = pivot_data.sort_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot_data.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(pivot_data.columns)))
    ax.set_yticks(np.arange(len(pivot_data.index)))
    ax.set_xticklabels(pivot_data.columns, rotation=45, ha="right")
    ax.set_yticklabels(pivot_data.index)
    for i in range(len(pivot_data.index)):
        for j in range(len(pivot_data.columns)):
            value = pivot_data.values[i, j]
            if not np.isnan(value):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="black", fontsize=8)
    ax.set_title(f"{metric} by Strategy and Payoff Matrix")
    fig.colorbar(im, ax=ax, label=metric)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def plot_strategy_robustness(
    robustness_df: pd.DataFrame,
    output_path: str | Path,
    dpi: int = 160,
) -> None:
    if robustness_df.empty:
        return
    sorted_df = robustness_df.sort_values("robustness_score", ascending=True)
    strategies = sorted_df["strategy"].tolist()
    scores = sorted_df["robustness_score"].tolist()
    colors = ["#d73027" if s < 0.5 else "#4575b4" if s < 0.7 else "#1a9850" for s in scores]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(strategies, scores, color=colors)
    ax.set_xlabel("Robustness Score")
    ax.set_title("Strategy Robustness to Payoff Matrix Changes")
    ax.set_xlim(0.0, 1.0)
    for i, (strategy, score) in enumerate(zip(strategies, scores)):
        ax.text(score + 0.01, i, f"{score:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def plot_rankings_by_matrix(
    rankings_df: pd.DataFrame,
    output_path: str | Path,
    metric: str = "mean_cooperation_rate",
    dpi: int = 160,
) -> None:
    if rankings_df.empty:
        return
    matrices = rankings_df["payoff_matrix"].unique()
    n_matrices = len(matrices)
    fig, axes = plt.subplots(1, n_matrices, figsize=(5 * n_matrices, 6), squeeze=False)
    for ax_idx, matrix_name in enumerate(matrices):
        matrix_data = rankings_df[rankings_df["payoff_matrix"] == matrix_name].sort_values("rank")
        strategies = matrix_data["strategy"].tolist()
        values = matrix_data[f"{metric}_value"].tolist()
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(strategies)))
        axes[0, ax_idx].barh(strategies, values, color=colors)
        axes[0, ax_idx].set_title(f"{matrix_name}")
        axes[0, ax_idx].set_xlabel(metric)
        axes[0, ax_idx].set_xlim(0.0, 1.0)
        for i, v in enumerate(values):
            axes[0, ax_idx].text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
    fig.suptitle("Strategy Rankings by Payoff Matrix", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def plot_cross_matrix_summary(
    summary_df: pd.DataFrame,
    output_path: str | Path,
    metric: str = "overall_mean",
    dpi: int = 160,
) -> None:
    if summary_df.empty:
        return
    sorted_df = summary_df.sort_values(metric, ascending=True)
    strategies = sorted_df["strategy"].tolist()
    means = sorted_df["overall_mean"].tolist()
    stds = sorted_df["overall_std"].tolist()
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(strategies, means, xerr=stds, color="steelblue", capsize=3)
    ax.set_xlabel(metric)
    ax.set_title("Overall Performance Across All Payoff Matrices")
    for i, (mean, std) in enumerate(zip(means, stds)):
        ax.text(mean + std + 0.01, i, f"{mean:.3f}±{std:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def plot_payoff_regret(
    regret_df: pd.DataFrame,
    output_path: str | Path,
    dpi: int = 160,
) -> None:
    if regret_df.empty:
        return
    pivot_regret = regret_df.pivot(index="strategy", columns="payoff_matrix", values="regret")
    pivot_regret = pivot_regret.sort_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot_regret.values, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(np.arange(len(pivot_regret.columns)))
    ax.set_yticks(np.arange(len(pivot_regret.index)))
    ax.set_xticklabels(pivot_regret.columns, rotation=45, ha="right")
    ax.set_yticklabels(pivot_regret.index)
    for i in range(len(pivot_regret.index)):
        for j in range(len(pivot_regret.columns)):
            value = pivot_regret.values[i, j]
            if not np.isnan(value):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="black", fontsize=8)
    ax.set_title("Regret by Strategy and Payoff Matrix")
    fig.colorbar(im, ax=ax, label="Regret")
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def plot_payoff_comparison_boxplot(
    results_df: pd.DataFrame,
    output_path: str | Path,
    metric: str = "cooperation_rate",
    dpi: int = 160,
) -> None:
    if results_df.empty:
        return
    strategies = sorted(results_df["strategy"].unique())
    matrices = sorted(results_df["payoff_matrix"].unique())
    n_strategies = len(strategies)
    n_matrices = len(matrices)
    fig, axes = plt.subplots(1, n_matrices, figsize=(4 * n_matrices, 5), squeeze=False)
    for ax_idx, matrix_name in enumerate(matrices):
        matrix_data = results_df[results_df["payoff_matrix"] == matrix_name]
        data_to_plot = []
        labels = []
        for strategy in strategies:
            strat_data = matrix_data[matrix_data["strategy"] == strategy][metric].dropna().tolist()
            data_to_plot.append(strat_data if strat_data else [0.0])
            labels.append(strategy)
        bp = axes[0, ax_idx].boxplot(data_to_plot, labels=labels, patch_artist=True)
        colors = plt.cm.Set2(np.linspace(0, 1, n_strategies))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
        axes[0, ax_idx].set_title(matrix_name)
        axes[0, ax_idx].set_ylabel(metric)
        axes[0, ax_idx].tick_params(axis="x", rotation=45)
    fig.suptitle(f"{metric} Comparison Across Payoff Matrices")
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)