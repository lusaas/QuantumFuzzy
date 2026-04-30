from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

from src.evaluators.relational_metrics import compute_behavioral_relational_metrics, compute_shock_metrics
from src.scenarios.common import METHOD_ORDER, MethodStack, shock_state, simulate_dynamic_self_play
from src.utils.io import save_dataframe
from src.visualization.trajectories import plot_shock_recovery_curves


def run_relational_shocks(
    config: Mapping[str, object],
    method_stack: MethodStack,
    output_dir: str | Path,
    dpi: int,
    seed: int,
) -> dict[str, object]:
    scenario_config = config["dynamic_suite"]["scenarios"]["relational_shocks"]  # type: ignore[index]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for offset, strategy_name in enumerate(METHOD_ORDER):
        frame = simulate_dynamic_self_play(
            strategy_name=strategy_name,
            policy=method_stack.policies_for_coupling(config, float(config["coupling"]["default_strength"]))[strategy_name],  # type: ignore[index]
            game=method_stack.game,
            config=config,
            scenario_name="relational_shocks",
            scenario_config=scenario_config,
            seed=seed + offset,
            pre_decision_hook=_shock_pre_hook,
            action_override_hook=_shock_action_override,
            post_update_hook=_shock_post_hook,
        )
        frames.append(frame)

    round_df = pd.concat(frames, ignore_index=True)
    behavior_episode_df, behavior_summary_df = compute_behavioral_relational_metrics(round_df)
    episode_df, summary_df = compute_shock_metrics(round_df, recovery_window=int(scenario_config["recovery_window"]))
    save_dataframe(round_df, csv_path=output_dir / "round_logs.csv", parquet_path=output_dir / "round_logs.parquet")
    save_dataframe(behavior_episode_df, csv_path=output_dir / "behavior_episode_metrics.csv")
    save_dataframe(behavior_summary_df, csv_path=output_dir / "behavior_summary.csv")
    save_dataframe(episode_df, csv_path=output_dir / "episode_metrics.csv")
    save_dataframe(summary_df, csv_path=output_dir / "summary.csv")
    plot_shock_recovery_curves(round_df, output_dir / "shock_recovery.png", dpi=dpi)
    merged_summary = summary_df.merge(
        behavior_summary_df.drop(columns=["episode_id"], errors="ignore"),
        on=["scenario", "strategy"],
        how="left",
    )
    return {
        "round_df": round_df,
        "episode_metrics": episode_df,
        "summary": merged_summary,
        "figure_paths": [str(output_dir / "shock_recovery.png")],
    }


def _shock_pre_hook(context: dict[str, object]) -> dict[str, object]:
    states = dict(context["states"])  # type: ignore[arg-type]
    payload: dict[str, object] = {}
    markers: list[str] = []
    for spec in context["scenario_config"].get("shocks", []):  # type: ignore[index]
        if int(spec["round"]) != int(context["round_id"]):
            continue
        if spec["shock_type"] in {"frustration_spike", "trust_drop", "internal_noise"}:
            targets = ("A", "B") if spec.get("target") == "both" else (str(spec.get("target", "A")),)
            for target in targets:
                states[target] = shock_state(
                    states[target],
                    shock_type=str(spec["shock_type"]),
                    magnitude=float(spec["shock_magnitude"]),
                    rng=context["rng"],  # type: ignore[arg-type]
                )
            markers.append(f"shock:{spec['shock_type']}")
            payload = {
                "shock_type": str(spec["shock_type"]),
                "shock_magnitude": float(spec["shock_magnitude"]),
            }
    return {"states": states, "event_markers": markers, "event_payload": payload}


def _shock_action_override(context: dict[str, object]) -> dict[str, object]:
    for spec in context["scenario_config"].get("shocks", []):  # type: ignore[index]
        start = int(spec["round"])
        duration = int(spec.get("duration", 1))
        current = int(context["round_id"])
        if spec["shock_type"] != "exogenous_defection" or not (start <= current < start + duration):
            continue
        target = str(spec.get("target", "A"))
        actions = {"action_a": context["action_a"], "action_b": context["action_b"]}
        if target == "A":
            actions["action_a"] = "D"
        elif target == "B":
            actions["action_b"] = "D"
        else:
            actions["action_a"] = "D"
            actions["action_b"] = "D"
        return {
            **actions,
            "event_markers": ["exogenous_defection"],
            "event_payload": {
                "shock_type": "exogenous_defection",
                "shock_magnitude": float(spec["shock_magnitude"]),
            },
        }
    return {}


def _shock_post_hook(context: dict[str, object]) -> dict[str, object]:
    return {}
