from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

from src.evaluators.relational_metrics import compute_coupling_metrics
from src.scenarios.common import METHOD_ORDER, MethodStack, simulate_dynamic_self_play
from src.utils.io import save_dataframe
from src.visualization.coupling_plots import plot_coupling_trends


def run_coupling_sweep(
    config: Mapping[str, object],
    method_stack: MethodStack,
    output_dir: str | Path,
    dpi: int,
    seed: int,
) -> dict[str, object]:
    scenario_config = config["dynamic_suite"]["scenarios"]["coupling_sweep"]  # type: ignore[index]
    coupling_levels = config["coupling"]["levels"]  # type: ignore[index]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for level_index, (label, strength) in enumerate(coupling_levels.items()):
        policies = method_stack.policies_for_coupling(config, float(strength))
        for strategy_index, strategy_name in enumerate(METHOD_ORDER):
            frame = simulate_dynamic_self_play(
                strategy_name=strategy_name,
                policy=policies[strategy_name],
                game=method_stack.game,
                config=config,
                scenario_name="coupling_sweep",
                scenario_config=scenario_config,
                seed=seed + level_index * 100 + strategy_index,
                coupling_label=str(label),
                coupling_strength=float(strength),
            )
            frames.append(frame)

    round_df = pd.concat(frames, ignore_index=True)
    episode_df, summary_df = compute_coupling_metrics(round_df)
    save_dataframe(round_df, csv_path=output_dir / "round_logs.csv", parquet_path=output_dir / "round_logs.parquet")
    save_dataframe(episode_df, csv_path=output_dir / "episode_metrics.csv")
    save_dataframe(summary_df, csv_path=output_dir / "summary.csv")
    plot_coupling_trends(summary_df, output_dir / "coupling_trends.png", dpi=dpi)
    return {
        "round_df": round_df,
        "episode_metrics": episode_df,
        "summary": summary_df,
        "figure_paths": [str(output_dir / "coupling_trends.png")],
    }
