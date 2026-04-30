from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def plot_recovery_trajectories(round_df: pd.DataFrame, output_path: str | Path, dpi: int = 160) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    grouped = (
        round_df.groupby(["strategy", "round_id"], as_index=False)
        .agg(
            mutual_cooperation_rate=("mutual_cooperation_flag", "mean"),
            trust_mean=("next_state_a_trust", "mean"),
            trust_partner_mean=("next_state_b_trust", "mean"),
        )
    )
    for strategy, frame in grouped.groupby("strategy"):
        axes[0].plot(frame["round_id"], frame["mutual_cooperation_rate"], marker="o", label=strategy)
        axes[1].plot(
            frame["round_id"],
            0.5 * (frame["trust_mean"] + frame["trust_partner_mean"]),
            marker="o",
            label=strategy,
        )
    axes[0].set_title("Recovery Of Mutual Cooperation")
    axes[1].set_title("Average Trust Trajectory")
    axes[0].set_xlabel("Round")
    axes[1].set_xlabel("Round")
    axes[0].set_ylabel("Rate")
    axes[1].set_ylabel("Trust")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend()
    _save(output_path, dpi)


def plot_shock_recovery_curves(round_df: pd.DataFrame, output_path: str | Path, dpi: int = 160) -> None:
    grouped = round_df.groupby(["strategy", "round_id"], as_index=False).agg(
        mutual_cooperation_rate=("mutual_cooperation_flag", "mean"),
        frustration_mean=("next_state_a_frustration", "mean"),
        frustration_partner_mean=("next_state_b_frustration", "mean"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for strategy, frame in grouped.groupby("strategy"):
        axes[0].plot(frame["round_id"], frame["mutual_cooperation_rate"], marker="o", label=strategy)
        axes[1].plot(
            frame["round_id"],
            0.5 * (frame["frustration_mean"] + frame["frustration_partner_mean"]),
            marker="o",
            label=strategy,
        )
    axes[0].set_title("Cooperation Recovery After Shock")
    axes[1].set_title("Frustration Response To Shock")
    for axis in axes:
        axis.set_xlabel("Round")
        axis.grid(alpha=0.2)
        axis.legend()
    _save(output_path, dpi)


def _save(path: str | Path, dpi: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
