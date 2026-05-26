from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_experiment_config(config_dir: str | Path = "config") -> dict[str, Any]:
    config_dir = Path(config_dir)
    config = {}
    for name in (
        "base.yaml",
        "fuzzy.yaml",
        "quantum.yaml",
        "benchmark.yaml",
        "predictive.yaml",
        "dynamic_tests.yaml",
        "coupling.yaml",
        "transition.yaml",
        "shocks.yaml",
        "extension.yaml",
    ):
        path = config_dir / name
        if path.exists():
            config = deep_merge(config, load_yaml(path))
    return config


def make_run_dir(output_root: str | Path, experiment_name: str, seed: int) -> Path:
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_root) / f"{experiment_name}_seed{seed}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def save_json(data: Any, path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=True)


def save_text(text: str, path: str | Path) -> None:
    Path(path).write_text(text, encoding="utf-8")


def save_dataframe(
    dataframe: pd.DataFrame,
    csv_path: str | Path | None = None,
    parquet_path: str | Path | None = None,
) -> dict[str, str]:
    saved_paths: dict[str, str] = {}
    if csv_path is not None:
        csv_target = Path(csv_path)
        csv_target.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_csv(csv_target, index=False)
        saved_paths["csv"] = str(csv_target)
    if parquet_path is not None:
        parquet_target = Path(parquet_path)
        parquet_target.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_parquet(parquet_target, index=False)
        saved_paths["parquet"] = str(parquet_target)
    return saved_paths


def snapshot_config(config: dict[str, Any], destination: str | Path) -> None:
    with Path(destination).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def tabular_records(rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(list(rows))
