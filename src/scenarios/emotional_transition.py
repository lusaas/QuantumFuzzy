from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

from src.evaluators.temporal_metrics import compute_regime_transition_matrix, compute_transition_metrics
from src.scenarios.common import METHOD_ORDER, MethodStack, apply_linear_drift, normalize_schedule, simulate_dynamic_self_play
from src.utils.io import save_dataframe
from src.visualization.transition_plots import plot_regime_transition_heatmap, plot_transition_curves


def run_emotional_transition(
    config: Mapping[str, object],
    method_stack: MethodStack,
    output_dir: str | Path,
    dpi: int,
    seed: int,
) -> dict[str, object]:
    scenario_config = config["dynamic_suite"]["scenarios"]["emotional_transition"]  # type: ignore[index]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    forward_schedule = normalize_schedule(scenario_config["emotional_drift_schedule"])  # type: ignore[index]
    reverse_schedule = normalize_schedule(scenario_config["hysteresis_schedule"])  # type: ignore[index]

    frames = []
    for direction_index, (direction, schedule) in enumerate((("forward", forward_schedule), ("reverse", reverse_schedule))):
        for strategy_index, strategy_name in enumerate(METHOD_ORDER):
            frame = simulate_dynamic_self_play(
                strategy_name=strategy_name,
                policy=method_stack.policies_for_coupling(config, float(config["coupling"]["default_strength"]))[strategy_name],  # type: ignore[index]
                game=method_stack.game,
                config=config,
                scenario_name="emotional_transition",
                scenario_config={**scenario_config, "rounds": scenario_config["rounds"]},
                seed=seed + direction_index * 100 + strategy_index,
                pre_decision_hook=_make_drift_hook(schedule, str(direction), int(scenario_config["rounds"])),
            )
            frames.append(frame)

    round_df = pd.concat(frames, ignore_index=True)
    episode_df, summary_df = compute_transition_metrics(
        round_df,
        ambiguous_band=tuple(config["transition"]["ambiguous_band"]),  # type: ignore[index]
    )
    transition_matrix_df = compute_regime_transition_matrix(round_df)
    save_dataframe(round_df, csv_path=output_dir / "round_logs.csv", parquet_path=output_dir / "round_logs.parquet")
    save_dataframe(episode_df, csv_path=output_dir / "episode_metrics.csv")
    save_dataframe(summary_df, csv_path=output_dir / "summary.csv")
    save_dataframe(transition_matrix_df, csv_path=output_dir / "transition_matrix.csv")
    plot_transition_curves(round_df, output_dir / "transition_curves.png", dpi=dpi)
    plot_regime_transition_heatmap(transition_matrix_df, output_dir / "transition_heatmap.png", dpi=dpi)
    return {
        "round_df": round_df,
        "episode_metrics": episode_df,
        "summary": summary_df,
        "transition_matrix": transition_matrix_df,
        "figure_paths": [
            str(output_dir / "transition_curves.png"),
            str(output_dir / "transition_heatmap.png"),
        ],
    }


def _make_drift_hook(schedule: Mapping[str, float], direction: str, rounds: int):
    def hook(context: dict[str, object]) -> dict[str, object]:
        progress = float(context["round_id"]) / max(rounds - 1, 1)
        states = context["states"]  # type: ignore[assignment]
        updated_states = {
            "A": apply_linear_drift(states["A"], schedule, progress=progress),
            "B": apply_linear_drift(states["B"], schedule, progress=progress),
        }
        return {
            "states": updated_states,
            "event_markers": ["emotional_drift"],
            "event_payload": {"drift_progress": progress},
            "transition_direction": direction,
        }

    return hook
