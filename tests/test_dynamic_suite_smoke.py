from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_dynamic_suite_cli_smoke(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.pipeline.run_dynamic_suite",
            "--predictive-episodes",
            "8",
            "--predictive-rounds",
            "5",
            "--predictive-self-play-episodes",
            "3",
            "--predictive-self-play-rounds",
            "5",
            "--dynamic-episodes",
            "3",
            "--dynamic-rounds",
            "6",
            "--output-root",
            str(tmp_path),
        ],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Dynamic suite completed." in result.stdout
    run_dirs = list(tmp_path.iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    metadata = json.loads((run_dir / "experiment_metadata.json").read_text(encoding="utf-8"))
    hypothesis_df = pd.read_csv(run_dir / "results" / "hypothesis_assessment.csv")
    coupling_summary = pd.read_csv(run_dir / "results" / "coupling_sweep_summary.csv")
    report_text = (run_dir / "reports" / "dynamic_relational_report.md").read_text(encoding="utf-8")

    assert set(summary["scenarios"]) == {
        "betrayal_recovery",
        "coupling_sweep",
        "emotional_transition",
        "relational_shocks",
        "temporal_separability",
    }
    assert metadata["figure_count"] >= 5
    assert {"hypothesis", "status", "effect_size"}.issubset(hypothesis_df.columns)
    assert {"strategy", "coupling_label", "mutual_cooperation_rate", "system_stability"}.issubset(coupling_summary.columns)
    assert "## Hipóteses" in report_text
    assert "## Tabela 1 — Benchmark Preditivo Preservado" in report_text
