from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


@dataclass
class ClusteringResult:
    window_features: pd.DataFrame
    clustered_windows: pd.DataFrame
    summary: pd.DataFrame


def extract_temporal_window_features(
    round_df: pd.DataFrame,
    window_size: int,
    step_size: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scenario, strategy, episode_id), frame in round_df.groupby(["scenario", "strategy", "episode_id"]):
        ordered = frame.sort_values("round_id").reset_index(drop=True)
        for start in range(0, max(len(ordered) - window_size + 1, 1), step_size):
            window = ordered.iloc[start : start + window_size]
            if window.empty:
                continue
            rows.append(
                {
                    "scenario": scenario,
                    "strategy": strategy,
                    "episode_id": int(episode_id),
                    "window_start": int(window["round_id"].iloc[0]),
                    "window_end": int(window["round_id"].iloc[-1]),
                    "mutual_cooperation_rate": float(((window["action_a"] == "C") & (window["action_b"] == "C")).mean()),
                    "conflict_rate": float(((window["action_a"] == "D") & (window["action_b"] == "D")).mean()),
                    "synchronization_rate": float((window["action_a"] == window["action_b"]).mean()),
                    "mean_probability": float(window[["probability_a", "probability_b"]].mean(axis=1).mean()),
                    "trust_mean": float(window[["state_a_trust", "state_b_trust"]].mean(axis=1).mean()),
                    "frustration_mean": float(window[["state_a_frustration", "state_b_frustration"]].mean(axis=1).mean()),
                    "payoff_mean": float(window[["payoff_a", "payoff_b"]].mean(axis=1).mean()),
                    "regime_mode": str(window["regime_label"].mode().iloc[0]),
                }
            )
    return pd.DataFrame(rows)


def cluster_temporal_windows(
    window_df: pd.DataFrame,
    n_clusters: int,
    method: str = "kmeans",
) -> ClusteringResult:
    if window_df.empty:
        empty = pd.DataFrame()
        return ClusteringResult(window_features=window_df, clustered_windows=empty, summary=empty)
    if method != "kmeans":
        raise ValueError(f"Unsupported clustering method: {method}")

    feature_columns = [
        "mutual_cooperation_rate",
        "conflict_rate",
        "synchronization_rate",
        "mean_probability",
        "trust_mean",
        "frustration_mean",
        "payoff_mean",
    ]
    clustered_frames = []
    summary_rows = []
    for strategy, strategy_df in window_df.groupby("strategy"):
        scaler = StandardScaler()
        scaled = scaler.fit_transform(strategy_df[feature_columns])
        effective_clusters = min(n_clusters, len(strategy_df))
        kmeans = KMeans(n_clusters=effective_clusters, n_init=20, random_state=42)
        labels = kmeans.fit_predict(scaled)
        projection = PCA(n_components=min(3, scaled.shape[1]), random_state=42).fit_transform(scaled)

        clustered = strategy_df.copy()
        clustered["cluster_id"] = labels
        clustered["projection_x"] = projection[:, 0]
        clustered["projection_y"] = projection[:, 1] if projection.shape[1] > 1 else 0.0
        clustered["projection_z"] = projection[:, 2] if projection.shape[1] > 2 else 0.0
        clustered_frames.append(clustered)

        silhouette = float(silhouette_score(scaled, labels)) if len(np.unique(labels)) > 1 else float("nan")
        interdistance = _mean_intercluster_distance(kmeans.cluster_centers_)
        compactness = _mean_intra_cluster_compactness(scaled, labels, kmeans.cluster_centers_)
        temporal_stability = _temporal_cluster_stability(clustered)
        summary_rows.append(
            {
                "scenario": "temporal_separability",
                "strategy": strategy,
                "silhouette_score": silhouette,
                "clustering_quality": silhouette,
                "inter_regime_distance": interdistance,
                "intraregime_compactness": compactness,
                "temporal_separability_score": float(silhouette * interdistance / max(compactness, 1e-6)),
                "cluster_stability": temporal_stability,
                "distinguishability": float(interdistance / max(compactness, 1e-6)),
            }
        )
    clustered_windows = pd.concat(clustered_frames, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    return ClusteringResult(window_features=window_df, clustered_windows=clustered_windows, summary=summary)


def _mean_intercluster_distance(centers: np.ndarray) -> float:
    if len(centers) <= 1:
        return float("nan")
    distances = []
    for index in range(len(centers)):
        for other in range(index + 1, len(centers)):
            distances.append(float(np.linalg.norm(centers[index] - centers[other])))
    return float(np.mean(distances))


def _mean_intra_cluster_compactness(features: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> float:
    distances = []
    for row, label in zip(features, labels):
        distances.append(float(np.linalg.norm(row - centers[int(label)])))
    return float(np.mean(distances))


def _temporal_cluster_stability(clustered: pd.DataFrame) -> float:
    change_rates = []
    for _, frame in clustered.groupby(["strategy", "episode_id"]):
        ordered = frame.sort_values("window_start")
        if len(ordered) <= 1:
            continue
        change_rates.append(float(ordered["cluster_id"].ne(ordered["cluster_id"].shift(1)).iloc[1:].mean()))
    if not change_rates:
        return float("nan")
    return float(1.0 - np.mean(change_rates))
