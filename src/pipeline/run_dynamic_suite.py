from __future__ import annotations

import argparse
import copy
from pathlib import Path

import pandas as pd

from src.evaluators.predictive_metrics import load_predictive_outputs
from src.pipeline.export_reports import write_consolidated_report
from src.pipeline.run_benchmark import run_predictive_benchmark
from src.pipeline.summarize_results import build_hypothesis_assessment, collect_primary_tables
from src.scenarios.betrayal_recovery import run_betrayal_recovery
from src.scenarios.common import prepare_method_stack
from src.scenarios.coupling_sweep import run_coupling_sweep
from src.scenarios.emotional_transition import run_emotional_transition
from src.scenarios.relational_shocks import run_relational_shocks
from src.scenarios.temporal_separability import run_temporal_separability
from src.utils.io import ensure_dir, load_experiment_config, make_run_dir, save_dataframe, save_json, snapshot_config
from src.utils.seed import set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the v2 dynamic relational benchmark suite.")
    parser.add_argument("--config-dir", default="config", help="Directory containing YAML configs.")
    parser.add_argument("--seed", type=int, default=None, help="Override seed.")
    parser.add_argument("--predictive-episodes", type=int, default=None, help="Override predictive episodes.")
    parser.add_argument("--predictive-rounds", type=int, default=None, help="Override predictive rounds.")
    parser.add_argument("--predictive-self-play-episodes", type=int, default=None, help="Override predictive self-play episodes.")
    parser.add_argument("--predictive-self-play-rounds", type=int, default=None, help="Override predictive self-play rounds.")
    parser.add_argument("--dynamic-episodes", type=int, default=None, help="Override episodes for dynamic scenarios.")
    parser.add_argument("--dynamic-rounds", type=int, default=None, help="Override rounds for dynamic scenarios.")
    parser.add_argument("--output-root", default=None, help="Override output root directory.")
    return parser.parse_args()


def apply_overrides(config: dict[str, object], args: argparse.Namespace) -> dict[str, object]:
    if args.seed is not None:
        config["experiment"]["seed"] = args.seed  # type: ignore[index]
        config["benchmark"]["classifier_random_state"] = args.seed  # type: ignore[index]
    if args.output_root is not None:
        config["experiment"]["output_root"] = args.output_root  # type: ignore[index]
    if args.predictive_episodes is not None:
        config["predictive"]["episodes"] = args.predictive_episodes  # type: ignore[index]
        config["simulation"]["episodes"] = args.predictive_episodes  # type: ignore[index]
    if args.predictive_rounds is not None:
        config["predictive"]["rounds_per_episode"] = args.predictive_rounds  # type: ignore[index]
        config["simulation"]["rounds_per_episode"] = args.predictive_rounds  # type: ignore[index]
    if args.predictive_self_play_episodes is not None:
        config["predictive"]["self_play_episodes"] = args.predictive_self_play_episodes  # type: ignore[index]
        config["simulation"]["self_play_episodes"] = args.predictive_self_play_episodes  # type: ignore[index]
    if args.predictive_self_play_rounds is not None:
        config["predictive"]["self_play_rounds"] = args.predictive_self_play_rounds  # type: ignore[index]
        config["simulation"]["self_play_rounds"] = args.predictive_self_play_rounds  # type: ignore[index]
    if args.dynamic_episodes is not None:
        for scenario_name, scenario_config in config["dynamic_suite"]["scenarios"].items():  # type: ignore[index]
            scenario_config["episodes"] = args.dynamic_episodes
    if args.dynamic_rounds is not None:
        for _, scenario_config in config["dynamic_suite"]["scenarios"].items():  # type: ignore[index]
            if "rounds" in scenario_config:
                scenario_config["rounds"] = args.dynamic_rounds
            if "hysteresis_rounds" in scenario_config:
                scenario_config["hysteresis_rounds"] = args.dynamic_rounds
        betrayal_config = config["dynamic_suite"]["scenarios"]["betrayal_recovery"]  # type: ignore[index]
        betrayal_config["betrayal_round"] = max(1, min(int(betrayal_config["betrayal_round"]), args.dynamic_rounds // 2))
        shock_config = config["dynamic_suite"]["scenarios"]["relational_shocks"]  # type: ignore[index]
        adjusted_shocks = []
        for index, shock in enumerate(shock_config["shocks"]):
            updated = dict(shock)
            updated["round"] = max(1, min(int(updated["round"]), max(args.dynamic_rounds - 1 - index, 1)))
            adjusted_shocks.append(updated)
        shock_config["shocks"] = adjusted_shocks
    return config


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_experiment_config(args.config_dir), args)
    run_dir = run_dynamic_suite(config)
    print(f"Dynamic suite completed. Results saved to: {run_dir}")


def run_dynamic_suite(config: dict[str, object]) -> str:
    seed = int(config["experiment"]["seed"])  # type: ignore[index]
    set_global_seed(seed)

    run_dir = make_run_dir(
        output_root=config["experiment"]["output_root"],  # type: ignore[index]
        experiment_name=str(config["predictive"]["experiment_name"]),  # type: ignore[index]
        seed=seed,
    )
    reports_dir = ensure_dir(Path(run_dir) / "reports")
    results_dir = ensure_dir(Path(run_dir) / "results")
    figures_dir = ensure_dir(Path(run_dir) / "figures")
    dynamic_root = ensure_dir(Path(run_dir) / "dynamic_suite")
    snapshot_config(config, Path(run_dir) / "config_snapshot.yaml")

    predictive_config = copy.deepcopy(config)
    predictive_config["simulation"]["episodes"] = int(config["predictive"]["episodes"])  # type: ignore[index]
    predictive_config["simulation"]["rounds_per_episode"] = int(config["predictive"]["rounds_per_episode"])  # type: ignore[index]
    predictive_config["simulation"]["self_play_episodes"] = int(config["predictive"]["self_play_episodes"])  # type: ignore[index]
    predictive_config["simulation"]["self_play_rounds"] = int(config["predictive"]["self_play_rounds"])  # type: ignore[index]
    predictive_config["experiment"]["output_root"] = str(Path(run_dir) / "predictive_baseline")
    predictive_run_dir = run_predictive_benchmark(predictive_config)
    predictive_outputs = load_predictive_outputs(predictive_run_dir)

    method_stack = prepare_method_stack(config, seed)
    dpi = int(config["benchmark"]["plots"]["dpi"])  # type: ignore[index]
    scenario_outputs = {
        "betrayal_recovery": run_betrayal_recovery(config, method_stack, dynamic_root / "betrayal_recovery", dpi, seed + 10),
        "coupling_sweep": run_coupling_sweep(config, method_stack, dynamic_root / "coupling_sweep", dpi, seed + 20),
        "emotional_transition": run_emotional_transition(config, method_stack, dynamic_root / "emotional_transition", dpi, seed + 30),
        "relational_shocks": run_relational_shocks(config, method_stack, dynamic_root / "relational_shocks", dpi, seed + 40),
        "temporal_separability": run_temporal_separability(config, method_stack, dynamic_root / "temporal_separability", dpi, seed + 50),
    }

    primary_tables = collect_primary_tables(predictive_outputs, scenario_outputs)
    hypothesis_df = build_hypothesis_assessment(predictive_outputs, scenario_outputs)
    figure_paths = []
    for scenario_name, payload in scenario_outputs.items():
        summary = payload["summary"]  # type: ignore[index]
        save_dataframe(summary, csv_path=results_dir / f"{scenario_name}_summary.csv")
        round_df = payload.get("round_df")
        if isinstance(round_df, pd.DataFrame):
            save_dataframe(round_df.head(2000), csv_path=results_dir / f"{scenario_name}_round_log_excerpt.csv")
        figure_paths.extend(payload.get("figure_paths", []))  # type: ignore[arg-type]
    save_dataframe(hypothesis_df, csv_path=results_dir / "hypothesis_assessment.csv")

    report_path = reports_dir / str(config["dynamic_suite"]["report_name"])  # type: ignore[index]
    report_content = write_consolidated_report(
        report_path=report_path,
        predictive_run_dir=predictive_run_dir,
        predictive_outputs=predictive_outputs,
        primary_tables=primary_tables,
        hypothesis_df=hypothesis_df,
        figure_paths=figure_paths,
    )
    ensure_dir("reports")
    Path("reports") .joinpath("qf_dynamic_relational_latest.md").write_text(report_content, encoding="utf-8")

    for figure_path in figure_paths:
        source = Path(figure_path)
        if source.exists():
            target = figures_dir / source.name
            target.write_bytes(source.read_bytes())

    metadata = {
        "seed": seed,
        "predictive_run_dir": predictive_run_dir,
        "dynamic_scenarios": list(scenario_outputs),
        "figure_count": len(figure_paths),
        "report_path": str(report_path),
    }
    summary = {
        "run_dir": str(run_dir),
        "predictive_run_dir": predictive_run_dir,
        "report_path": str(report_path),
        "scenarios": list(scenario_outputs),
        "figure_count": len(figure_paths),
    }
    save_json(metadata, Path(run_dir) / "experiment_metadata.json")
    save_json(summary, Path(run_dir) / "summary.json")
    return str(run_dir)


if __name__ == "__main__":
    main()
