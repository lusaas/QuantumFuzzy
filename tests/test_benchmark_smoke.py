from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_cli_smoke(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.pipeline.run_benchmark",
            "--episodes",
            "8",
            "--rounds",
            "5",
            "--self-play-episodes",
            "3",
            "--self-play-rounds",
            "5",
            "--output-root",
            str(tmp_path),
        ],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Benchmark completed." in result.stdout
    run_dirs = list(tmp_path.iterdir())
    assert len(run_dirs) == 1

    run_dir = run_dirs[0]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    predictive_metrics = pd.read_csv(run_dir / "results" / "predictive_metrics.csv")
    predictive_by_source = pd.read_csv(run_dir / "results" / "predictive_metrics_by_source.csv")
    behavior_summary = pd.read_csv(run_dir / "results" / "behavior_summary.csv")
    round_level_dataset = pd.read_csv(run_dir / "processed" / "round_level_dataset.csv")
    metadata = json.loads((run_dir / "experiment_metadata.json").read_text(encoding="utf-8"))

    assert summary["round_level_rows"] > 0
    assert set(predictive_metrics["strategy"]) == {
        "classical_fuzzy",
        "quantum_fuzzy",
        "quantum_fuzzy_classifier",
    }
    assert {"strategy", "cooperation_rate", "mean_average_payoff"}.issubset(behavior_summary.columns)
    assert {
        "source_strategy",
        "cooperation_probability",
        "current_action",
        "next_action",
        "updated_trust",
        "quantum_feature_1",
    }.issubset(round_level_dataset.columns)
    assert set(round_level_dataset["source_strategy"].unique()) == {
        "classical_fuzzy",
        "quantum_fuzzy",
        "quantum_fuzzy_uncoupled",
    }
    assert "quantum_fuzzy_uncoupled_generated" in set(predictive_by_source["evaluation_dataset"])
    assert metadata["classifier_source_strategy"] == "quantum_fuzzy"
