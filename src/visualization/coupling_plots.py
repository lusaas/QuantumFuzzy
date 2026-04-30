from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def plot_coupling_trends(summary_df: pd.DataFrame, output_path: str | Path, dpi: int = 160) -> None:
    ordered_labels = ["zero", "low", "medium", "high"]
    label_to_position = {label: index for index, label in enumerate(ordered_labels)}
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for strategy, frame in summary_df.groupby("strategy"):
        ordered = frame.sort_values("coupling_label", key=lambda series: series.map(label_to_position))
        axes[0].plot(ordered["coupling_label"], ordered["mutual_cooperation_rate"], marker="o", label=strategy)
        axes[1].plot(ordered["coupling_label"], ordered["system_stability"], marker="o", label=strategy)
    axes[0].set_title("Coupling vs Mutual Cooperation")
    axes[1].set_title("Coupling vs System Stability")
    for axis in axes:
        axis.set_xlabel("Coupling Level")
        axis.set_ylim(0.0, 1.0)
        axis.grid(alpha=0.2)
        axis.legend()
    _save(output_path, dpi)


def _save(path: str | Path, dpi: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
