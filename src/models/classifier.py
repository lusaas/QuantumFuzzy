from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.game.payoff import action_to_numeric
from src.models.baseline import DecisionOutput, QuantumFuzzyDecisionModel, decide_action


CLASSIFIER_FEATURE_COLUMNS = [
    "trust",
    "stress",
    "empathy",
    "frustration",
    "fuzzy_coop_score",
    "fuzzy_conflict_score",
    "quantum_feature_1",
    "quantum_feature_2",
    "quantum_partner_feature_1",
    "quantum_partner_feature_2",
    "quantum_joint_cooperation",
    "quantum_joint_conflict",
    "previous_action_self_numeric",
    "previous_action_other_numeric",
    "cumulative_payoff",
    "mutual_cooperation_count",
    "mutual_defection_count",
    "round_progress",
]


@dataclass
class TrainedClassifierBundle:
    best_model_name: str
    best_model: object
    feature_columns: list[str]
    target_column: str
    metrics_table: pd.DataFrame
    split_indices: dict[str, list[int]]
    test_predictions: pd.DataFrame

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "best_model.pkl").open("wb") as handle:
            pickle.dump(self.best_model, handle)
        with (directory / "feature_columns.pkl").open("wb") as handle:
            pickle.dump(self.feature_columns, handle)


def build_classifier_feature_row(
    agent_id: str,
    state,
    history: Mapping[str, object],
    quantum_metadata: Mapping[str, object],
) -> dict[str, float]:
    other_id = "B" if agent_id == "A" else "A"
    previous_actions = history["previous_actions"]  # type: ignore[index]
    cumulative_payoff = history["cumulative_payoff"]  # type: ignore[index]

    if agent_id == "A":
        quantum_feature_1 = float(quantum_metadata["a_cooperation_active"])
        quantum_feature_2 = float(quantum_metadata["a_conflict_active"])
        quantum_partner_feature_1 = float(quantum_metadata["b_cooperation_active"])
        quantum_partner_feature_2 = float(quantum_metadata["b_conflict_active"])
    else:
        quantum_feature_1 = float(quantum_metadata["b_cooperation_active"])
        quantum_feature_2 = float(quantum_metadata["b_conflict_active"])
        quantum_partner_feature_1 = float(quantum_metadata["a_cooperation_active"])
        quantum_partner_feature_2 = float(quantum_metadata["a_conflict_active"])

    return {
        "trust": float(state.trust),
        "stress": float(state.stress),
        "empathy": float(state.empathy),
        "frustration": float(state.frustration),
        "fuzzy_coop_score": float(quantum_metadata[f"{agent_id}_fuzzy_coop_score"]),
        "fuzzy_conflict_score": float(quantum_metadata[f"{agent_id}_fuzzy_conflict_score"]),
        "quantum_feature_1": quantum_feature_1,
        "quantum_feature_2": quantum_feature_2,
        "quantum_partner_feature_1": quantum_partner_feature_1,
        "quantum_partner_feature_2": quantum_partner_feature_2,
        "quantum_joint_cooperation": float(quantum_metadata["joint_cooperation"]),
        "quantum_joint_conflict": float(quantum_metadata["joint_conflict"]),
        "previous_action_self_numeric": action_to_numeric(previous_actions[agent_id]),
        "previous_action_other_numeric": action_to_numeric(previous_actions[other_id]),
        "cumulative_payoff": float(cumulative_payoff[agent_id]),
        "mutual_cooperation_count": float(history["mutual_cooperation_count"]),  # type: ignore[index]
        "mutual_defection_count": float(history["mutual_defection_count"]),  # type: ignore[index]
        "round_progress": float(history["round_index"]),  # type: ignore[index]
    }


def train_classifiers(
    round_level_dataset: pd.DataFrame,
    benchmark_config: Mapping[str, object],
    target_column: str,
) -> TrainedClassifierBundle:
    dataset = round_level_dataset.copy()
    dataset = dataset[dataset[target_column].notna()].copy()
    dataset["target_numeric"] = dataset[target_column].map(action_to_numeric)

    indices = dataset.index.to_numpy()
    y = dataset["target_numeric"].to_numpy()

    if bool(benchmark_config.get("split_by_episode", True)):
        groups = dataset["episode_id"].to_numpy()
        outer_split = GroupShuffleSplit(
            n_splits=1,
            test_size=float(benchmark_config["test_size"]),
            random_state=int(benchmark_config["classifier_random_state"]),
        )
        train_val_positions, test_positions = next(outer_split.split(indices, y, groups=groups))
        train_val_idx = indices[train_val_positions]
        test_idx = indices[test_positions]

        inner_groups = dataset.loc[train_val_idx, "episode_id"].to_numpy()
        inner_split = GroupShuffleSplit(
            n_splits=1,
            test_size=float(benchmark_config["validation_size"]),
            random_state=int(benchmark_config["classifier_random_state"]) + 1,
        )
        train_positions, val_positions = next(
            inner_split.split(
                train_val_idx,
                dataset.loc[train_val_idx, "target_numeric"].to_numpy(),
                groups=inner_groups,
            )
        )
        train_idx = train_val_idx[train_positions]
        val_idx = train_val_idx[val_positions]
    else:
        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=float(benchmark_config["test_size"]),
            stratify=y,
            random_state=int(benchmark_config["classifier_random_state"]),
        )
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=float(benchmark_config["validation_size"]),
            stratify=dataset.loc[train_val_idx, "target_numeric"],
            random_state=int(benchmark_config["classifier_random_state"]) + 1,
        )

    model_specs = {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=int(benchmark_config["classifier_random_state"]),
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=9,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=int(benchmark_config["classifier_random_state"]),
        ),
        "gradient_boosting": GradientBoostingClassifier(
            random_state=int(benchmark_config["classifier_random_state"]),
        ),
    }

    metrics_rows: list[dict[str, object]] = []
    feature_columns = list(CLASSIFIER_FEATURE_COLUMNS)
    X_train = dataset.loc[train_idx, feature_columns]
    y_train = dataset.loc[train_idx, "target_numeric"]
    X_val = dataset.loc[val_idx, feature_columns]
    y_val = dataset.loc[val_idx, "target_numeric"]

    for model_name in benchmark_config["classifiers"]:  # type: ignore[index]
        estimator = model_specs[str(model_name)]
        estimator.fit(X_train, y_train)
        val_probabilities = _predict_probabilities(estimator, X_val)
        val_predictions = (val_probabilities >= 0.5).astype(int)
        metrics_rows.append(
            {
                "model_name": str(model_name),
                "validation_accuracy": accuracy_score(y_val, val_predictions),
                "validation_precision": precision_score(y_val, val_predictions, zero_division=0),
                "validation_recall": recall_score(y_val, val_predictions, zero_division=0),
                "validation_f1": f1_score(y_val, val_predictions, zero_division=0),
                "validation_roc_auc": roc_auc_score(y_val, val_probabilities),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values("validation_f1", ascending=False)
    best_model_name = str(metrics_df.iloc[0]["model_name"])
    best_model = model_specs[best_model_name]
    best_model.fit(dataset.loc[train_val_idx, feature_columns], dataset.loc[train_val_idx, "target_numeric"])

    X_test = dataset.loc[test_idx, feature_columns]
    y_test = dataset.loc[test_idx, "target_numeric"]
    test_probabilities = _predict_probabilities(best_model, X_test)
    test_predictions = (test_probabilities >= 0.5).astype(int)

    metrics_df["selected_for_test"] = metrics_df["model_name"] == best_model_name
    metrics_df["test_accuracy"] = np.nan
    metrics_df["test_precision"] = np.nan
    metrics_df["test_recall"] = np.nan
    metrics_df["test_f1"] = np.nan
    metrics_df["test_roc_auc"] = np.nan
    selected_mask = metrics_df["model_name"] == best_model_name
    metrics_df.loc[selected_mask, "test_accuracy"] = accuracy_score(y_test, test_predictions)
    metrics_df.loc[selected_mask, "test_precision"] = precision_score(y_test, test_predictions, zero_division=0)
    metrics_df.loc[selected_mask, "test_recall"] = recall_score(y_test, test_predictions, zero_division=0)
    metrics_df.loc[selected_mask, "test_f1"] = f1_score(y_test, test_predictions, zero_division=0)
    metrics_df.loc[selected_mask, "test_roc_auc"] = roc_auc_score(y_test, test_probabilities)

    test_predictions_df = dataset.loc[test_idx].copy()
    test_predictions_df["classifier_probability"] = test_probabilities
    test_predictions_df["classifier_prediction"] = np.where(test_predictions == 1, "C", "D")

    return TrainedClassifierBundle(
        best_model_name=best_model_name,
        best_model=best_model,
        feature_columns=feature_columns,
        target_column=target_column,
        metrics_table=metrics_df,
        split_indices={
            "train": train_idx.tolist(),
            "validation": val_idx.tolist(),
            "test": test_idx.tolist(),
        },
        test_predictions=test_predictions_df,
    )


class ClassifierPolicy:
    def __init__(
        self,
        bundle: TrainedClassifierBundle,
        quantum_model: QuantumFuzzyDecisionModel,
        threshold: float = 0.5,
    ) -> None:
        self.bundle = bundle
        self.quantum_model = quantum_model
        self.threshold = threshold

    def predict_pair(
        self,
        states: Mapping[str, object],
        history: Mapping[str, object],
        stochastic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[dict[str, DecisionOutput], pd.DataFrame]:
        quantum_predictions, encoding_result = self.quantum_model.predict_pair(
            states=states,
            history=history,
            stochastic=False,
            rng=rng,
        )
        measurements = encoding_result.measurements
        quantum_metadata = {
            "a_cooperation_active": measurements.local_active_probabilities["a_cooperation_active"],
            "a_conflict_active": measurements.local_active_probabilities["a_conflict_active"],
            "b_cooperation_active": measurements.local_active_probabilities["b_cooperation_active"],
            "b_conflict_active": measurements.local_active_probabilities["b_conflict_active"],
            "joint_cooperation": measurements.joint_probabilities["joint_cooperation"],
            "joint_conflict": measurements.joint_probabilities["joint_conflict"],
            "A_fuzzy_coop_score": quantum_predictions["A"].metadata["fuzzy_coop_score"],
            "A_fuzzy_conflict_score": quantum_predictions["A"].metadata["fuzzy_conflict_score"],
            "B_fuzzy_coop_score": quantum_predictions["B"].metadata["fuzzy_coop_score"],
            "B_fuzzy_conflict_score": quantum_predictions["B"].metadata["fuzzy_conflict_score"],
        }
        feature_rows = []
        for agent_id, state in states.items():
            row = build_classifier_feature_row(
                agent_id=agent_id,
                state=state,
                history=history,
                quantum_metadata=quantum_metadata,
            )
            row["agent_id"] = agent_id
            feature_rows.append(row)
        feature_frame = pd.DataFrame(feature_rows)
        probabilities = _predict_probabilities(
            self.bundle.best_model,
            feature_frame[self.bundle.feature_columns],
        )

        predictions: dict[str, DecisionOutput] = {}
        for index, agent_id in enumerate(feature_frame["agent_id"]):
            probability = float(probabilities[index])
            action = decide_action(probability, threshold=self.threshold, stochastic=stochastic, rng=rng)
            metadata = {
                **feature_rows[index],
                "underlying_quantum_probability": quantum_predictions[agent_id].cooperation_probability,
            }
            predictions[str(agent_id)] = DecisionOutput(
                cooperation_probability=probability,
                action=action,
                metadata=metadata,
            )
        return predictions, feature_frame


def _predict_probabilities(model, features: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(features)[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(features), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))
    return np.asarray(model.predict(features), dtype=float)
