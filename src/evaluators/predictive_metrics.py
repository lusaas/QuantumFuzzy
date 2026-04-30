from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_predictive_outputs(run_dir: str | Path) -> dict[str, pd.DataFrame]:
    run_path = Path(run_dir)
    results_dir = run_path / "results"
    return {
        "predictive_metrics": pd.read_csv(results_dir / "predictive_metrics.csv"),
        "predictive_metrics_by_source": pd.read_csv(results_dir / "predictive_metrics_by_source.csv"),
        "behavior_summary": pd.read_csv(results_dir / "behavior_summary.csv"),
        "behavior_summary_all": pd.read_csv(results_dir / "behavior_summary_all.csv"),
        "cost_metrics": pd.read_csv(results_dir / "cost_metrics.csv"),
        "separability_metrics": pd.read_csv(results_dir / "separability_metrics.csv"),
    }
