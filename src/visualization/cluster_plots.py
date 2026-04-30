from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def plot_cluster_projection(clustered_windows: pd.DataFrame, output_path: str | Path, dpi: int = 160) -> None:
    plt.figure(figsize=(7.0, 5.8))
    for strategy, frame in clustered_windows.groupby("strategy"):
        scatter = plt.scatter(
            frame["projection_x"],
            frame["projection_y"],
            c=frame["cluster_id"],
            cmap="tab10",
            s=36,
            alpha=0.75,
            label=strategy,
        )
    plt.xlabel("Projection X")
    plt.ylabel("Projection Y")
    plt.title("Temporal Regime Clusters")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.colorbar(scatter, label="Cluster")
    _save(output_path, dpi)


def _save(path: str | Path, dpi: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
