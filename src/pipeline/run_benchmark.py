from __future__ import annotations

import argparse
import copy
import platform
from importlib.metadata import version

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.fuzzy.inference import build_fuzzy_engine
from src.game.ipd import IteratedPrisonersDilemma
from src.game.payoff import PayoffMatrix
from src.models.baseline import ClassicalFuzzyDecisionModel, QuantumFuzzyDecisionModel
from src.models.classifier import ClassifierPolicy, train_classifiers
from src.models.evaluation import (
    compute_behavioral_metrics,
    compute_separability,
    evaluate_dataset_predictions,
    summarize_costs,
)
from src.pipeline.build_dataset import build_episode_level_dataset, build_round_level_dataset
from src.pipeline.simulate import run_sensitivity_analysis, simulate_policy_self_play, simulate_source_pair_dataset
from src.utils.io import ensure_dir, load_experiment_config, make_run_dir, save_dataframe, save_json, snapshot_config
from src.utils.plots import (
    plot_behavior_boxplots,
    plot_membership_functions,
    plot_predictive_metrics,
    plot_roc_curves,
    plot_sensitivity_curves,
)
from src.utils.profiling import profile_callable
from src.utils.seed import set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the quantum-fuzzy IPD benchmark.")
    parser.add_argument("--config-dir", default="config", help="Directory containing YAML configs.")
    parser.add_argument("--seed", type=int, default=None, help="Override experiment seed.")
    parser.add_argument("--episodes", type=int, default=None, help="Override predictive episodes.")
    parser.add_argument("--rounds", type=int, default=None, help="Override predictive rounds per episode.")
    parser.add_argument("--self-play-episodes", type=int, default=None, help="Override self-play episodes.")
    parser.add_argument("--self-play-rounds", type=int, default=None, help="Override self-play rounds.")
    parser.add_argument("--output-root", default=None, help="Override output root directory.")
    return parser.parse_args()


def apply_overrides(config: dict[str, object], args: argparse.Namespace) -> dict[str, object]:
    if args.seed is not None:
        config["experiment"]["seed"] = args.seed  # type: ignore[index]
        config["benchmark"]["classifier_random_state"] = args.seed  # type: ignore[index]
    if args.episodes is not None:
        config["simulation"]["episodes"] = args.episodes  # type: ignore[index]
    if args.rounds is not None:
        config["simulation"]["rounds_per_episode"] = args.rounds  # type: ignore[index]
    if args.self_play_episodes is not None:
        config["simulation"]["self_play_episodes"] = args.self_play_episodes  # type: ignore[index]
    if args.self_play_rounds is not None:
        config["simulation"]["self_play_rounds"] = args.self_play_rounds  # type: ignore[index]
    if args.output_root is not None:
        config["experiment"]["output_root"] = args.output_root  # type: ignore[index]
    return config


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_experiment_config(args.config_dir), args)
    run_dir = run_predictive_benchmark(config)
    print(f"Benchmark completed. Results saved to: {run_dir}")


def run_predictive_benchmark(config: dict[str, object]) -> str:
    seed = int(config["experiment"]["seed"])  # type: ignore[index]
    set_global_seed(seed)

    run_dir = make_run_dir(
        output_root=config["experiment"]["output_root"],  # type: ignore[index]
        experiment_name=config["experiment"]["name"],  # type: ignore[index]
        seed=seed,
    )
    raw_dir = ensure_dir(run_dir / "raw")
    processed_dir = ensure_dir(run_dir / "processed")
    results_dir = ensure_dir(run_dir / "results")
    figures_dir = ensure_dir(run_dir / "figures")
    models_dir = ensure_dir(run_dir / "models")
    snapshot_config(config, run_dir / "config_snapshot.yaml")

    fuzzy_engine = build_fuzzy_engine(config)
    dpi = int(config["benchmark"]["plots"]["dpi"])  # type: ignore[index]
    plot_membership_functions(
        fuzzy_engine.repository,
        figures_dir / "membership_functions.png",
        dpi=dpi,
    )

    game = IteratedPrisonersDilemma(PayoffMatrix.from_config(config["ipd"]["payoffs"]))  # type: ignore[index]
    classical_model = ClassicalFuzzyDecisionModel(fuzzy_engine, config["fuzzy"])  # type: ignore[index]
    quantum_model = QuantumFuzzyDecisionModel(
        fuzzy_engine,
        config["fuzzy"],  # type: ignore[index]
        config["quantum"],  # type: ignore[index]
    )
    uncoupled_quantum_config = copy.deepcopy(config["quantum"])  # type: ignore[index]
    uncoupled_quantum_config["coupling_strength"] = 0.0
    uncoupled_quantum_config["use_entanglement"] = False
    quantum_uncoupled_model = QuantumFuzzyDecisionModel(
        fuzzy_engine,
        config["fuzzy"],  # type: ignore[index]
        uncoupled_quantum_config,
    )

    classical_pair_profile = profile_callable(
        simulate_source_pair_dataset,
        "classical_fuzzy",
        config,
        game,
        classical_model,
        quantum_model,
        quantum_uncoupled_model,
        seed,
    )
    quantum_pair_profile = profile_callable(
        simulate_source_pair_dataset,
        "quantum_fuzzy",
        config,
        game,
        classical_model,
        quantum_model,
        quantum_uncoupled_model,
        seed + 1,
    )
    quantum_uncoupled_pair_profile = profile_callable(
        simulate_source_pair_dataset,
        "quantum_fuzzy_uncoupled",
        config,
        game,
        classical_model,
        quantum_model,
        quantum_uncoupled_model,
        seed + 2,
    )

    pair_round_df = pd.concat(
        [
            classical_pair_profile.value,
            quantum_pair_profile.value,
            quantum_uncoupled_pair_profile.value,
        ],
        ignore_index=True,
    )
    round_level_df = build_round_level_dataset(pair_round_df)
    episode_level_df = build_episode_level_dataset(round_level_df)

    save_dataframe(
        pair_round_df,
        csv_path=raw_dir / "pair_round_records.csv",
        parquet_path=raw_dir / "pair_round_records.parquet" if config["dataset"]["export_parquet"] else None,  # type: ignore[index]
    )
    save_dataframe(
        round_level_df,
        csv_path=processed_dir / "round_level_dataset.csv",
        parquet_path=processed_dir / "round_level_dataset.parquet" if config["dataset"]["export_parquet"] else None,  # type: ignore[index]
    )
    save_dataframe(
        episode_level_df,
        csv_path=processed_dir / "episode_level_dataset.csv",
        parquet_path=processed_dir / "episode_level_dataset.parquet" if config["dataset"]["export_parquet"] else None,  # type: ignore[index]
    )

    classical_round_df = round_level_df[round_level_df["source_strategy"] == "classical_fuzzy"].reset_index(drop=True)
    quantum_round_df = round_level_df[round_level_df["source_strategy"] == "quantum_fuzzy"].reset_index(drop=True)
    quantum_uncoupled_round_df = round_level_df[
        round_level_df["source_strategy"] == "quantum_fuzzy_uncoupled"
    ].reset_index(drop=True)

    classifier_profile = profile_callable(
        train_classifiers,
        quantum_round_df,
        config["benchmark"],  # type: ignore[index]
        str(config["dataset"]["target_column"]),  # type: ignore[index]
    )
    classifier_bundle = classifier_profile.value
    classifier_bundle.save(models_dir)
    classifier_bundle.metrics_table.to_csv(results_dir / "classifier_metrics.csv", index=False)

    quantum_test_df = classifier_bundle.test_predictions.copy()
    classical_eval_df = select_holdout_subset(
        classical_round_df,
        test_size=float(config["benchmark"]["test_size"]),  # type: ignore[index]
        random_state=seed,
    )
    quantum_uncoupled_eval_df = select_holdout_subset(
        quantum_uncoupled_round_df,
        test_size=float(config["benchmark"]["test_size"]),  # type: ignore[index]
        random_state=seed + 11,
    )

    predictive_main_df = evaluate_dataset_predictions(
        quantum_test_df,
        dataset_label="quantum_fuzzy_generated",
        include_classifier=True,
    )
    predictive_main_df = predictive_main_df[
        predictive_main_df["strategy"].isin(["classical_fuzzy", "quantum_fuzzy", "quantum_fuzzy_classifier"])
    ].reset_index(drop=True)
    predictive_main_df.to_csv(results_dir / "predictive_metrics.csv", index=False)

    predictive_by_source_df = pd.concat(
        [
            evaluate_dataset_predictions(
                classical_eval_df,
                dataset_label="classical_fuzzy_generated",
                include_classifier=False,
            ),
            evaluate_dataset_predictions(
                quantum_test_df,
                dataset_label="quantum_fuzzy_generated",
                include_classifier=True,
            ),
            evaluate_dataset_predictions(
                quantum_uncoupled_eval_df,
                dataset_label="quantum_fuzzy_uncoupled_generated",
                include_classifier=False,
            ),
        ],
        ignore_index=True,
    )
    predictive_by_source_df.to_csv(results_dir / "predictive_metrics_by_source.csv", index=False)

    coupling_ablation_df = predictive_by_source_df[
        predictive_by_source_df["strategy"].isin(["quantum_fuzzy", "quantum_fuzzy_uncoupled"])
    ].reset_index(drop=True)
    coupling_ablation_df.to_csv(results_dir / "coupling_ablation_predictive.csv", index=False)

    classifier_policy = ClassifierPolicy(classifier_bundle, quantum_model)

    classical_self_profile = profile_callable(
        simulate_policy_self_play,
        "classical_fuzzy",
        classical_model,
        config,
        game,
        seed + int(config["benchmark"]["self_play_seed_offset"]),  # type: ignore[index]
    )
    quantum_self_profile = profile_callable(
        simulate_policy_self_play,
        "quantum_fuzzy",
        quantum_model,
        config,
        game,
        seed + int(config["benchmark"]["self_play_seed_offset"]) + 1,  # type: ignore[index]
    )
    classifier_self_profile = profile_callable(
        simulate_policy_self_play,
        "quantum_fuzzy_classifier",
        classifier_policy,
        config,
        game,
        seed + int(config["benchmark"]["self_play_seed_offset"]) + 2,  # type: ignore[index]
    )
    quantum_uncoupled_self_profile = profile_callable(
        simulate_policy_self_play,
        "quantum_fuzzy_uncoupled",
        quantum_uncoupled_model,
        config,
        game,
        seed + int(config["benchmark"]["self_play_seed_offset"]) + 3,  # type: ignore[index]
    )

    self_play_rounds_df = pd.concat(
        [
            classical_self_profile.value,
            quantum_self_profile.value,
            classifier_self_profile.value,
            quantum_uncoupled_self_profile.value,
        ],
        ignore_index=True,
    )
    self_play_rounds_df.to_csv(processed_dir / "self_play_rounds.csv", index=False)

    episode_behavior_df, behavior_summary_df = compute_behavioral_metrics(
        self_play_rounds=self_play_rounds_df,
        stabilization_window=int(config["ipd"]["stabilization_window"]),  # type: ignore[index]
    )
    behavior_main_df = behavior_summary_df[
        behavior_summary_df["strategy"].isin(["classical_fuzzy", "quantum_fuzzy", "quantum_fuzzy_classifier"])
    ].reset_index(drop=True)
    behavior_main_df.to_csv(results_dir / "behavior_summary.csv", index=False)
    episode_behavior_df.to_csv(results_dir / "behavior_episode_metrics.csv", index=False)
    behavior_summary_df.to_csv(results_dir / "behavior_summary_all.csv", index=False)
    behavior_summary_df[
        behavior_summary_df["strategy"].isin(["quantum_fuzzy", "quantum_fuzzy_uncoupled"])
    ].to_csv(results_dir / "coupling_ablation_behavior.csv", index=False)

    quantum_test_episode_ids = sorted(set(int(value) for value in quantum_test_df["episode_id"].unique()))
    quantum_pair_test_df = quantum_pair_profile.value[
        quantum_pair_profile.value["episode_id"].isin(quantum_test_episode_ids)
    ].reset_index(drop=True)
    sensitivity_df = run_sensitivity_analysis(
        pair_round_df=quantum_pair_test_df,
        classical_model=classical_model,
        quantum_model=quantum_model,
        quantum_uncoupled_model=quantum_uncoupled_model,
        classifier_policy=classifier_policy,
        config=config,
        seed=seed,
    )
    sensitivity_df.to_csv(results_dir / "sensitivity_metrics.csv", index=False)

    separability_df = pd.DataFrame(
        [
            compute_separability(
                quantum_test_df,
                feature_columns=["fuzzy_coop_score", "fuzzy_conflict_score"],
                label_column="current_action",
                strategy="classical_fuzzy",
                evaluation_dataset="quantum_fuzzy_generated",
            ),
            compute_separability(
                quantum_test_df,
                feature_columns=[
                    "quantum_feature_1",
                    "quantum_feature_2",
                    "quantum_partner_feature_1",
                    "quantum_partner_feature_2",
                    "quantum_joint_cooperation",
                    "quantum_joint_conflict",
                ],
                label_column="current_action",
                strategy="quantum_fuzzy",
                evaluation_dataset="quantum_fuzzy_generated",
            ),
            compute_separability(
                quantum_uncoupled_eval_df,
                feature_columns=[
                    "quantum_uncoupled_feature_1",
                    "quantum_uncoupled_feature_2",
                    "quantum_uncoupled_partner_feature_1",
                    "quantum_uncoupled_partner_feature_2",
                    "quantum_uncoupled_joint_cooperation",
                    "quantum_uncoupled_joint_conflict",
                ],
                label_column="current_action",
                strategy="quantum_fuzzy_uncoupled",
                evaluation_dataset="quantum_fuzzy_uncoupled_generated",
            ),
        ]
    )
    separability_df.to_csv(results_dir / "separability_metrics.csv", index=False)

    cost_records = {
        "classical_fuzzy": aggregate_cost_metrics(
            profile_results=[classical_pair_profile, classical_self_profile],
            episode_count=int(config["simulation"]["episodes"]) + int(config["simulation"]["self_play_episodes"]),  # type: ignore[index]
            round_count=(
                int(config["simulation"]["episodes"]) * int(config["simulation"]["rounds_per_episode"])  # type: ignore[index]
                + int(config["simulation"]["self_play_episodes"]) * int(config["simulation"]["self_play_rounds"])  # type: ignore[index]
            ),
        ),
        "quantum_fuzzy": aggregate_cost_metrics(
            profile_results=[quantum_pair_profile, quantum_self_profile],
            episode_count=int(config["simulation"]["episodes"]) + int(config["simulation"]["self_play_episodes"]),  # type: ignore[index]
            round_count=(
                int(config["simulation"]["episodes"]) * int(config["simulation"]["rounds_per_episode"])  # type: ignore[index]
                + int(config["simulation"]["self_play_episodes"]) * int(config["simulation"]["self_play_rounds"])  # type: ignore[index]
            ),
        ),
        "quantum_fuzzy_classifier": aggregate_cost_metrics(
            profile_results=[classifier_profile, classifier_self_profile],
            episode_count=int(config["simulation"]["self_play_episodes"]),  # type: ignore[index]
            round_count=int(config["simulation"]["self_play_episodes"]) * int(config["simulation"]["self_play_rounds"]),  # type: ignore[index]
        ),
        "quantum_fuzzy_uncoupled": aggregate_cost_metrics(
            profile_results=[quantum_uncoupled_pair_profile, quantum_uncoupled_self_profile],
            episode_count=int(config["simulation"]["episodes"]) + int(config["simulation"]["self_play_episodes"]),  # type: ignore[index]
            round_count=(
                int(config["simulation"]["episodes"]) * int(config["simulation"]["rounds_per_episode"])  # type: ignore[index]
                + int(config["simulation"]["self_play_episodes"]) * int(config["simulation"]["self_play_rounds"])  # type: ignore[index]
            ),
        ),
    }
    cost_df = summarize_costs(cost_records)
    cost_df.to_csv(results_dir / "cost_metrics.csv", index=False)

    plot_predictive_metrics(predictive_main_df, figures_dir / "predictive_metrics.png", dpi=dpi)
    plot_behavior_boxplots(
        episode_behavior_df[
            episode_behavior_df["strategy"].isin(["classical_fuzzy", "quantum_fuzzy", "quantum_fuzzy_classifier"])
        ],
        figures_dir / "behavior_boxplots.png",
        dpi=dpi,
    )
    plot_sensitivity_curves(
        sensitivity_df[
            sensitivity_df["strategy"].isin(
                ["classical_fuzzy", "quantum_fuzzy", "quantum_fuzzy_classifier"]
            )
        ],
        figures_dir / "sensitivity_curves.png",
        dpi=dpi,
    )
    plot_roc_curves(
        y_true=quantum_test_df["current_action"].map({"D": 0, "C": 1}),
        probability_map={
            "classical_fuzzy": quantum_test_df["classical_cooperation_probability"],
            "quantum_fuzzy": quantum_test_df["quantum_cooperation_probability"],
            "quantum_fuzzy_classifier": quantum_test_df["classifier_probability"],
        },
        output_path=figures_dir / "roc_curves.png",
        dpi=dpi,
    )

    robustness_rows = []
    strategy_specs = {
        "classical_fuzzy": classical_model,
        "quantum_fuzzy": quantum_model,
        "quantum_fuzzy_classifier": classifier_policy,
        "quantum_fuzzy_uncoupled": quantum_uncoupled_model,
    }
    for robustness_seed in config["benchmark"]["robustness_seeds"]:  # type: ignore[index]
        for strategy_name, policy in strategy_specs.items():
            robustness_df = simulate_policy_self_play(
                strategy_name=strategy_name,
                policy=policy,
                config=config,
                game=game,
                seed=int(robustness_seed) + 5000,
            )
            _, summary_df = compute_behavioral_metrics(
                self_play_rounds=robustness_df,
                stabilization_window=int(config["ipd"]["stabilization_window"]),  # type: ignore[index]
            )
            summary_row = summary_df.iloc[0].to_dict()
            summary_row["seed"] = int(robustness_seed)
            summary_row["strategy"] = strategy_name
            robustness_rows.append(summary_row)
    robustness_df = pd.DataFrame(robustness_rows)
    robustness_df.to_csv(results_dir / "robustness_by_seed.csv", index=False)

    metadata = {
        "seed": seed,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependency_versions": {
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scikit-learn": version("scikit-learn"),
            "matplotlib": version("matplotlib"),
            "PyYAML": version("PyYAML"),
            "qiskit": version("qiskit"),
            "qiskit-aer": version("qiskit-aer"),
            "pyarrow": version("pyarrow"),
        },
        "dataset_sources": ["classical_fuzzy", "quantum_fuzzy", "quantum_fuzzy_uncoupled"],
        "classifier_source_strategy": str(config["benchmark"]["classifier_source_strategy"]),  # type: ignore[index]
        "quantum_test_episode_ids": quantum_test_episode_ids,
        "split_indices": classifier_bundle.split_indices,
    }
    save_json(metadata, run_dir / "experiment_metadata.json")

    summary = {
        "run_dir": str(run_dir),
        "seed": seed,
        "predictive_metrics_path": str(results_dir / "predictive_metrics.csv"),
        "predictive_metrics_by_source_path": str(results_dir / "predictive_metrics_by_source.csv"),
        "behavior_summary_path": str(results_dir / "behavior_summary.csv"),
        "sensitivity_metrics_path": str(results_dir / "sensitivity_metrics.csv"),
        "cost_metrics_path": str(results_dir / "cost_metrics.csv"),
        "best_classifier": classifier_bundle.best_model_name,
        "round_level_rows": int(len(round_level_df)),
        "episode_level_rows": int(len(episode_level_df)),
    }
    save_json(summary, run_dir / "summary.json")
    return str(run_dir)


def select_holdout_subset(dataframe: pd.DataFrame, test_size: float, random_state: int) -> pd.DataFrame:
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    positions = next(splitter.split(dataframe, groups=dataframe["episode_id"]))
    _, test_positions = positions
    return dataframe.iloc[test_positions].reset_index(drop=True)


def aggregate_cost_metrics(profile_results, episode_count: int, round_count: int) -> dict[str, float]:
    total_seconds = float(sum(profile.elapsed_seconds for profile in profile_results))
    peak_memory = float(max(profile.peak_python_memory_mb for profile in profile_results))
    rss_delta = float(sum(profile.rss_delta_mb for profile in profile_results))
    return {
        "total_seconds": total_seconds,
        "seconds_per_episode": total_seconds / max(episode_count, 1),
        "seconds_per_round": total_seconds / max(round_count, 1),
        "rss_delta_mb": rss_delta,
        "peak_python_memory_mb": peak_memory,
    }


if __name__ == "__main__":
    main()
