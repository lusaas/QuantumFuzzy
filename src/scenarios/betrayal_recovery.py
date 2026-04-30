from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

from src.evaluators.relational_metrics import compute_behavioral_relational_metrics, compute_betrayal_recovery_metrics
from src.scenarios.common import METHOD_ORDER, MethodStack, simulate_dynamic_self_play
from src.utils.io import save_dataframe
from src.visualization.trajectories import plot_recovery_trajectories


def run_betrayal_recovery(
    config: Mapping[str, object],
    method_stack: MethodStack,
    output_dir: str | Path,
    dpi: int,
    seed: int,
) -> dict[str, object]:
    scenario_config = config["dynamic_suite"]["scenarios"]["betrayal_recovery"]  # type: ignore[index]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for offset, strategy_name in enumerate(METHOD_ORDER):
        frame = simulate_dynamic_self_play(
            strategy_name=strategy_name,
            policy=method_stack.policies_for_coupling(config, float(config["coupling"]["default_strength"]))[strategy_name],  # type: ignore[index]
            game=method_stack.game,
            config=config,
            scenario_name="betrayal_recovery",
            scenario_config=scenario_config,
            seed=seed + offset,
            initial_state_bounds=scenario_config["initial_state_bounds"],  # type: ignore[index]
            action_override_hook=_betrayal_override,
        )
        frames.append(frame)

    round_df = pd.concat(frames, ignore_index=True)
    behavior_episode_df, behavior_summary_df = compute_behavioral_relational_metrics(round_df)
    episode_df, summary_df = compute_betrayal_recovery_metrics(
        round_df,
        betrayal_round=int(scenario_config["betrayal_round"]),
        recovery_window=int(scenario_config["recovery_window"]),
    )
    save_dataframe(round_df, csv_path=output_dir / "round_logs.csv", parquet_path=output_dir / "round_logs.parquet")
    save_dataframe(behavior_episode_df, csv_path=output_dir / "behavior_episode_metrics.csv")
    save_dataframe(behavior_summary_df, csv_path=output_dir / "behavior_summary.csv")
    save_dataframe(episode_df, csv_path=output_dir / "relational_episode_metrics.csv")
    save_dataframe(summary_df, csv_path=output_dir / "summary.csv")
    plot_recovery_trajectories(round_df, output_dir / "recovery_trajectories.png", dpi=dpi)
    merged_summary = summary_df.merge(
        behavior_summary_df.drop(columns=["episode_id"], errors="ignore"),
        on=["scenario", "strategy"],
        how="left",
    )
    return {
        "round_df": round_df,
        "episode_metrics": episode_df,
        "summary": merged_summary,
        "figure_paths": [str(output_dir / "recovery_trajectories.png")],
    }


def _betrayal_override(context: dict[str, object]) -> dict[str, object]:
    betrayal_round = int(context["scenario_config"]["betrayal_round"])  # type: ignore[index]
    if int(context["round_id"]) != betrayal_round:
        return {}
    return {
        "action_a": "D",
        "action_b": "C",
        "event_markers": ["induced_betrayal", "unilateral_defection"],
        "event_payload": {"betrayal_round": betrayal_round},
    }
