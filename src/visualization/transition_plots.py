from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def plot_transition_curves(round_df: pd.DataFrame, output_path: str | Path, dpi: int = 160) -> None:
    grouped = round_df.groupby(["strategy", "transition_direction", "round_id"], as_index=False).agg(
        mean_probability=("probability_a", "mean"),
        partner_probability=("probability_b", "mean"),
        mean_cooperation=("mutual_cooperation_flag", "mean"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for (strategy, direction), frame in grouped.groupby(["strategy", "transition_direction"]):
        label = f"{strategy} [{direction}]"
        axes[0].plot(frame["round_id"], 0.5 * (frame["mean_probability"] + frame["partner_probability"]), label=label)
        axes[1].plot(frame["round_id"], frame["mean_cooperation"], label=label)
    axes[0].set_title("Emotional Transition Curves")
    axes[1].set_title("Cooperation Regime Transition")
    axes[0].set_ylabel("Cooperation Probability")
    axes[1].set_ylabel("Mutual Cooperation Rate")
    for axis in axes:
        axis.set_xlabel("Round")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    _save(output_path, dpi)


def plot_regime_transition_heatmap(transition_df: pd.DataFrame, output_path: str | Path, dpi: int = 160) -> None:
    strategies = sorted(transition_df["strategy"].unique())
    figure, axes = plt.subplots(1, len(strategies), figsize=(5 * max(len(strategies), 1), 4.5))
    if len(strategies) == 1:
        axes = [axes]
    for axis, strategy in zip(axes, strategies):
        frame = transition_df[transition_df["strategy"] == strategy]
        pivot = frame.pivot_table(
            index="source_regime",
            columns="target_regime",
            values="probability",
            aggfunc="mean",
            fill_value=0.0,
        )
        image = axis.imshow(pivot.to_numpy(), cmap="viridis", vmin=0.0, vmax=max(float(pivot.to_numpy().max()), 1e-9))
        axis.set_title(strategy)
        axis.set_xticks(range(len(pivot.columns)))
        axis.set_xticklabels(pivot.columns, rotation=45, ha="right")
        axis.set_yticks(range(len(pivot.index)))
        axis.set_yticklabels(pivot.index)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    _save(output_path, dpi)


def _save(path: str | Path, dpi: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
