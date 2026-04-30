from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import auc, roc_curve


def _finalize_figure(path: str | Path, dpi: int = 160) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def plot_membership_functions(repository, output_path: str | Path, dpi: int = 160) -> None:
    variable_names = list(repository.variables)
    figure, axes = plt.subplots(len(variable_names), 1, figsize=(8, 2.8 * len(variable_names)))
    if len(variable_names) == 1:
        axes = [axes]
    for axis, variable_name in zip(axes, variable_names):
        variable = repository.variables[variable_name]
        universe = variable.universe
        for term_name, membership in variable.terms.items():
            axis.plot(universe, membership(universe), label=term_name)
        axis.set_title(variable_name.title())
        axis.set_ylim(-0.02, 1.02)
        axis.set_xlim(0.0, 1.0)
        axis.grid(alpha=0.2)
        axis.legend(loc="upper right")
    _finalize_figure(output_path, dpi=dpi)


def plot_predictive_metrics(metrics_df: pd.DataFrame, output_path: str | Path, dpi: int = 160) -> None:
    pivot = metrics_df.set_index("strategy")[["accuracy", "f1", "roc_auc"]]
    axis = pivot.plot(kind="bar", figsize=(9, 4.5), rot=0)
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Score")
    axis.set_title("Predictive Comparison")
    axis.grid(axis="y", alpha=0.2)
    _finalize_figure(output_path, dpi=dpi)


def plot_roc_curves(
    y_true: pd.Series,
    probability_map: dict[str, pd.Series],
    output_path: str | Path,
    dpi: int = 160,
) -> None:
    plt.figure(figsize=(6.5, 5.0))
    for label, probabilities in probability_map.items():
        fpr, tpr, _ = roc_curve(y_true, probabilities)
        score = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{label} (AUC={score:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.2)
    _finalize_figure(output_path, dpi=dpi)


def plot_behavior_boxplots(behavior_df: pd.DataFrame, output_path: str | Path, dpi: int = 160) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    behavior_df.boxplot(column="cooperation_rate", by="strategy", ax=axes[0])
    behavior_df.boxplot(column="average_payoff", by="strategy", ax=axes[1])
    axes[0].set_title("Cooperation Rate")
    axes[1].set_title("Average Payoff")
    fig.suptitle("Behavioral Self-Play Comparison")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.set_xlabel("")
    _finalize_figure(output_path, dpi=dpi)


def plot_sensitivity_curves(sensitivity_df: pd.DataFrame, output_path: str | Path, dpi: int = 160) -> None:
    plt.figure(figsize=(7.5, 4.5))
    for strategy, group in sensitivity_df.groupby("strategy"):
        ordered = group.sort_values("epsilon")
        plt.plot(
            ordered["epsilon"],
            ordered["mean_probability_shift"],
            marker="o",
            label=strategy,
        )
    plt.xlabel("Emotion Perturbation (epsilon)")
    plt.ylabel("Mean |Delta p(cooperate)|")
    plt.title("Sensitivity To Emotional Perturbations")
    plt.grid(alpha=0.2)
    plt.legend()
    _finalize_figure(output_path, dpi=dpi)
