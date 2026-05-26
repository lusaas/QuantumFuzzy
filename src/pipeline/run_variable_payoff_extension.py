from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from src.fuzzy.inference import build_fuzzy_engine
from src.game.ipd import IteratedPrisonersDilemma
from src.game.payoff import PayoffMatrix
from src.models.baseline import (
    ClassicalFuzzyDecisionModel,
    FuzzyOnlyDecisionModel,
    QuantumFuzzyDecisionModel,
    QuantumMaxDecisionModel,
)
from src.models.classifier import ClassifierPolicy, train_classifiers
from src.models.payoff_sensitivity import (
    compute_cross_matrix_summary,
    compute_incentive_robustness,
    compute_payoff_regret,
    compute_payoff_sensitivity_metrics,
    compute_strategy_rankings,
)
from src.pipeline.build_dataset import build_round_level_dataset
from src.pipeline.simulate import simulate_payoff_sweep
from src.utils.io import ensure_dir, load_experiment_config, make_run_dir, save_dataframe, save_json, snapshot_config
from src.utils.seed import set_global_seed
from src.visualization.payoff_plots import (
    plot_cross_matrix_summary,
    plot_payoff_comparison_boxplot,
    plot_payoff_regret,
    plot_payoff_sensitivity_heatmap,
    plot_rankings_by_matrix,
    plot_strategy_robustness,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the variable payoff extension benchmark.")
    parser.add_argument("--config-dir", default="config", help="Directory containing YAML configs.")
    parser.add_argument("--seed", type=int, default=None, help="Override seed.")
    parser.add_argument("--output-root", default=None, help="Override output root directory.")
    parser.add_argument("--matrices", type=str, default=None, help="Comma-separated list of matrices to run.")
    parser.add_argument("--strategies", type=str, default=None, help="Comma-separated list of strategies to run.")
    return parser.parse_args()


def apply_overrides(config: dict[str, object], args: argparse.Namespace) -> dict[str, object]:
    if args.seed is not None:
        config["extension"]["experiment"]["seed"] = args.seed
    if args.output_root is not None:
        config["extension"]["experiment"]["output_root"] = args.output_root
    return config


def build_all_models(config: dict[str, object]):
    fuzzy_engine = build_fuzzy_engine(config)

    classical_model = ClassicalFuzzyDecisionModel(
        fuzzy_engine,
        config["fuzzy"],
    )

    fuzzy_only_config = copy.deepcopy(config["fuzzy"])
    fuzzy_only_config["history_weight"] = 0.0
    fuzzy_only_model = FuzzyOnlyDecisionModel(fuzzy_engine, fuzzy_only_config)

    quantum_model = QuantumFuzzyDecisionModel(
        fuzzy_engine,
        config["fuzzy"],
        config["quantum"],
    )

    quantum_max_config = copy.deepcopy(config["quantum"])
    quantum_max_config["coupling_strength"] = float(config["quantum_max"]["coupling_strength"])
    quantum_max_config["local_weight"] = float(config["quantum_max"]["local_weight"])
    quantum_max_config["partner_weight"] = float(config["quantum_max"]["partner_weight"])
    quantum_max_config["joint_weight"] = float(config["quantum_max"]["joint_weight"])
    quantum_max_config["history_weight"] = float(config["quantum_max"]["history_weight"])
    quantum_max_model = QuantumMaxDecisionModel(fuzzy_engine, config["fuzzy"], quantum_max_config)

    uncoupled_quantum_config = copy.deepcopy(config["quantum"])
    uncoupled_quantum_config["coupling_strength"] = 0.0
    uncoupled_quantum_config["use_entanglement"] = False
    quantum_uncoupled_model = QuantumFuzzyDecisionModel(fuzzy_engine, config["fuzzy"], uncoupled_quantum_config)

    return {
        "classical_fuzzy": classical_model,
        "fuzzy_only": fuzzy_only_model,
        "quantum_fuzzy": quantum_model,
        "quantum_max": quantum_max_model,
        "quantum_fuzzy_uncoupled": quantum_uncoupled_model,
        "classical": classical_model,
        "fuzzy_only": fuzzy_only_model,
        "quantum": quantum_model,
        "quantum_max": quantum_max_model,
        "quantum_uncoupled": quantum_uncoupled_model,
    }, {
        "classical_fuzzy": "quantum_fuzzy",
        "fuzzy_only": "quantum_fuzzy",
        "quantum_fuzzy": "quantum_fuzzy",
        "quantum_max": "quantum_fuzzy",
        "quantum_fuzzy_uncoupled": "quantum_fuzzy_uncoupled",
    }


def run_payoff_sweep_for_matrix(
    matrix_config: dict[str, object],
    strategy_names: list[str],
    all_models: dict,
    config: dict[str, object],
    seed: int,
    run_dir: Path,
) -> dict[str, pd.DataFrame]:
    matrix_name = str(matrix_config["name"])
    payoff = PayoffMatrix(
        temptation=int(matrix_config["T"]),
        reward=int(matrix_config["R"]),
        punishment=int(matrix_config["P"]),
        sucker=int(matrix_config["S"]),
    )
    game = IteratedPrisonersDilemma(payoff)

    matrix_dir = ensure_dir(run_dir / "matrices" / matrix_name)
    results = {}

    for strategy_name in strategy_names:
        policy = all_models.get(strategy_name)
        if policy is None:
            continue

        df = simulate_payoff_sweep(
            strategy_name=strategy_name,
            policy=policy,
            config=config,
            game=game,
            seed=seed,
            payoff_matrix_name=matrix_name,
        )
        results[strategy_name] = df
        save_dataframe(df, csv_path=matrix_dir / f"{strategy_name}.csv")

    return results


def compute_payoff_sweep_metrics(all_results: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for matrix_name, strategy_results in all_results.items():
        for strategy_name, df in strategy_results.items():
            if df.empty:
                continue
            cooperation_rate = float(((df["action_a"] == "C").mean() + (df["action_b"] == "C").mean()) / 2.0)
            mean_payoff = float((df["payoff_a"].sum() + df["payoff_b"].sum()) / (2.0 * len(df)))
            conflict_rate = float(((df["action_a"] == "D") & (df["action_b"] == "D")).mean())
            rows.append({
                "strategy": strategy_name,
                "payoff_matrix": matrix_name,
                "cooperation_rate": cooperation_rate,
                "mean_payoff": mean_payoff,
                "conflict_rate": conflict_rate,
                "episodes": int(df["episode_id"].nunique()),
                "rounds": int(df["round_id"].nunique()),
            })
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config_dir)
    config = apply_overrides(config, args)
    run_extension(config)


def run_extension(config: dict[str, object]) -> str:
    seed = int(config["extension"]["experiment"]["seed"])
    set_global_seed(seed)

    run_dir = make_run_dir(
        output_root=config["extension"]["experiment"]["output_root"],
        experiment_name="qf_payoff_extension",
        seed=seed,
    )
    results_dir = ensure_dir(run_dir / "results")
    figures_dir = ensure_dir(run_dir / "figures")
    snapshot_config(config, run_dir / "config_snapshot.yaml")

    all_models, classifier_source = build_all_models(config["extension"])

    matrices_config = config["extension"]["payoff_sweep"]["matrices"]
    strategy_names = ["classical_fuzzy", "fuzzy_only", "quantum_fuzzy", "quantum_max"]

    all_results = {}
    for matrix_cfg in matrices_config:
        results = run_payoff_sweep_for_matrix(
            matrix_config=matrix_cfg,
            strategy_names=strategy_names,
            all_models=all_models,
            config={"extension": config["extension"]},
            seed=seed,
            run_dir=run_dir,
        )
        all_results[str(matrix_cfg["name"])] = results

    metrics_df = compute_payoff_sweep_metrics(all_results)
    save_dataframe(metrics_df, csv_path=results_dir / "payoff_sweep_metrics.csv")

    sensitivity_df = compute_payoff_sensitivity_metrics(
        metrics_df,
        payoff_column="payoff_matrix",
        metric_columns=["cooperation_rate", "mean_payoff", "conflict_rate"],
    )
    save_dataframe(sensitivity_df, csv_path=results_dir / "payoff_sensitivity_summary.csv")

    robustness_df = compute_incentive_robustness(sensitivity_df, reference_matrix="standard", metric="mean_cooperation_rate")
    save_dataframe(robustness_df, csv_path=results_dir / "incentive_robustness.csv")

    rankings_df = compute_strategy_rankings(sensitivity_df, metric="mean_cooperation_rate")
    save_dataframe(rankings_df, csv_path=results_dir / "strategy_rankings.csv")

    summary_df = compute_cross_matrix_summary(metrics_df, metric="cooperation_rate")
    save_dataframe(summary_df, csv_path=results_dir / "cross_matrix_summary.csv")

    regret_df = compute_payoff_regret(metrics_df, cooperation_metric="cooperation_rate")
    save_dataframe(regret_df, csv_path=results_dir / "payoff_regret.csv")

    dpi = int(config["extension"]["benchmark"]["plots"]["dpi"])

    plot_payoff_sensitivity_heatmap(
        sensitivity_df,
        figures_dir / "payoff_sensitivity_heatmap.png",
        metric="mean_cooperation_rate",
        dpi=dpi,
    )
    plot_strategy_robustness(
        robustness_df,
        figures_dir / "strategy_robustness.png",
        dpi=dpi,
    )
    plot_rankings_by_matrix(
        rankings_df,
        figures_dir / "rankings_by_matrix.png",
        metric="mean_cooperation_rate",
        dpi=dpi,
    )
    plot_cross_matrix_summary(
        summary_df,
        figures_dir / "cross_matrix_summary.png",
        metric="overall_mean",
        dpi=dpi,
    )
    plot_payoff_regret(
        regret_df,
        figures_dir / "payoff_regret.png",
        dpi=dpi,
    )
    plot_payoff_comparison_boxplot(
        metrics_df,
        figures_dir / "payoff_comparison_boxplot.png",
        metric="cooperation_rate",
        dpi=dpi,
    )

    metadata = {
        "seed": seed,
        "matrices": [str(m["name"]) for m in matrices_config],
        "strategies": strategy_names,
        "total_episodes_per_matrix": int(config["extension"]["simulation"]["self_play_episodes"]),
        "rounds_per_episode": int(config["extension"]["simulation"]["self_play_rounds"]),
    }
    save_json(metadata, run_dir / "experiment_metadata.json")

    summary = {
        "run_dir": str(run_dir),
        "results_dir": str(results_dir),
        "figures_dir": str(figures_dir),
        "matrices_run": list(all_results.keys()),
        "strategies_run": strategy_names,
        "metrics_path": str(results_dir / "payoff_sweep_metrics.csv"),
    }
    save_json(summary, run_dir / "summary.json")

    print(f"Payoff sweep extension completed. Results saved to: {run_dir}")
    return str(run_dir)


if __name__ == "__main__":
    main()