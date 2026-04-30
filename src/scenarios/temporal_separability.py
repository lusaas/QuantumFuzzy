from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

from src.evaluators.clustering_metrics import cluster_temporal_windows, extract_temporal_window_features
from src.scenarios.common import METHOD_ORDER, MethodStack, simulate_dynamic_self_play
from src.utils.io import save_dataframe
from src.visualization.cluster_plots import plot_cluster_projection


REGIME_BOUNDS = {
    "cooperative_stable": {
        "trust": [0.78, 0.95],
        "stress": [0.10, 0.30],
        "empathy": [0.70, 0.92],
        "frustration": [0.05, 0.20],
    },
    "retaliatory": {
        "trust": [0.35, 0.60],
        "stress": [0.25, 0.55],
        "empathy": [0.35, 0.70],
        "frustration": [0.30, 0.55],
    },
    "unstable": {
        "trust": [0.35, 0.70],
        "stress": [0.25, 0.65],
        "empathy": [0.30, 0.75],
        "frustration": [0.25, 0.70],
    },
    "persistent_conflict": {
        "trust": [0.05, 0.25],
        "stress": [0.55, 0.90],
        "empathy": [0.05, 0.25],
        "frustration": [0.65, 0.95],
    },
    "delayed_recovery": {
        "trust": [0.55, 0.82],
        "stress": [0.18, 0.50],
        "empathy": [0.45, 0.82],
        "frustration": [0.15, 0.42],
    },
}


def run_temporal_separability(
    config: Mapping[str, object],
    method_stack: MethodStack,
    output_dir: str | Path,
    dpi: int,
    seed: int,
) -> dict[str, object]:
    scenario_config = config["dynamic_suite"]["scenarios"]["temporal_separability"]  # type: ignore[index]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for regime_index, regime_label in enumerate(scenario_config["regime_labels"]):  # type: ignore[index]
        for strategy_index, strategy_name in enumerate(METHOD_ORDER):
            frame = simulate_dynamic_self_play(
                strategy_name=strategy_name,
                policy=method_stack.policies_for_coupling(config, float(config["coupling"]["default_strength"]))[strategy_name],  # type: ignore[index]
                game=method_stack.game,
                config=config,
                scenario_name="temporal_separability",
                scenario_config=scenario_config,
                seed=seed + regime_index * 100 + strategy_index,
                initial_state_bounds=REGIME_BOUNDS[str(regime_label)],
                pre_decision_hook=_regime_pre_hook(str(regime_label)),
                action_override_hook=_regime_action_hook(str(regime_label)),
            )
            frames.append(frame)

    round_df = pd.concat(frames, ignore_index=True)
    window_df = extract_temporal_window_features(
        round_df,
        window_size=int(scenario_config["window_size"]),
        step_size=int(scenario_config["step_size"]),
    )
    clustering_result = cluster_temporal_windows(
        window_df,
        n_clusters=int(scenario_config["n_clusters"]),
        method=str(scenario_config["clustering_method"]),
    )
    save_dataframe(round_df, csv_path=output_dir / "round_logs.csv", parquet_path=output_dir / "round_logs.parquet")
    save_dataframe(window_df, csv_path=output_dir / "window_features.csv")
    save_dataframe(clustering_result.clustered_windows, csv_path=output_dir / "clustered_windows.csv")
    save_dataframe(clustering_result.summary, csv_path=output_dir / "summary.csv")
    plot_cluster_projection(clustering_result.clustered_windows, output_dir / "cluster_projection.png", dpi=dpi)
    return {
        "round_df": round_df,
        "window_features": window_df,
        "clustered_windows": clustering_result.clustered_windows,
        "summary": clustering_result.summary,
        "figure_paths": [str(output_dir / "cluster_projection.png")],
    }


def _regime_pre_hook(regime_label: str):
    def hook(context: dict[str, object]) -> dict[str, object]:
        payload = {"intended_regime": regime_label}
        markers = [f"target_regime:{regime_label}"]
        if regime_label == "unstable" and int(context["round_id"]) % 6 == 0:
            return {
                "event_markers": markers + ["volatility_window"],
                "event_payload": payload,
            }
        return {"event_markers": markers, "event_payload": payload, "intended_regime": regime_label}

    return hook


def _regime_action_hook(regime_label: str):
    def hook(context: dict[str, object]) -> dict[str, object]:
        if regime_label == "retaliatory" and int(context["round_id"]) in {8, 16, 24}:
            return {
                "action_a": "D",
                "event_markers": ["retaliatory_nudge"],
            }
        if regime_label == "delayed_recovery" and int(context["round_id"]) == 10:
            return {
                "action_a": "D",
                "action_b": "C",
                "event_markers": ["delayed_recovery_betrayal"],
            }
        return {}

    return hook
