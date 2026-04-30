from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd


def build_hypothesis_assessment(
    predictive_outputs: Mapping[str, pd.DataFrame],
    scenario_outputs: Mapping[str, Mapping[str, object]],
) -> pd.DataFrame:
    predictive = predictive_outputs["predictive_metrics"].set_index("strategy")
    betrayal = scenario_outputs["betrayal_recovery"]["summary"].set_index("strategy")  # type: ignore[index]
    coupling = scenario_outputs["coupling_sweep"]["summary"]  # type: ignore[index]
    transition = scenario_outputs["emotional_transition"]["summary"]  # type: ignore[index]
    shocks = scenario_outputs["relational_shocks"]["summary"].set_index("strategy")  # type: ignore[index]
    separability = scenario_outputs["temporal_separability"]["summary"].set_index("strategy")  # type: ignore[index]

    rows = []
    quantum_high = coupling[(coupling["strategy"] == "quantum_fuzzy") & (coupling["coupling_label"] == "high")]
    quantum_zero = coupling[(coupling["strategy"] == "quantum_fuzzy") & (coupling["coupling_label"] == "zero")]
    h1_gain = float(quantum_high["mutual_cooperation_rate"].mean() - quantum_zero["mutual_cooperation_rate"].mean())
    rows.append(_hypothesis_row("H1", h1_gain > 0.03, h1_gain, "Higher mutual cooperation under stronger coupling in Quantum-Fuzzy."))

    h2_gain = float(
        betrayal.loc["classical_fuzzy", "collapse_rate"] - betrayal.loc["quantum_fuzzy", "collapse_rate"]
    )
    rows.append(_hypothesis_row("H2", h2_gain > 0.02, h2_gain, "Lower collapse after betrayal indicates better rupture/recovery modeling."))

    forward_transition = transition[transition["transition_direction"] == "forward"].set_index("strategy")
    h3_gain = float(
        forward_transition.loc["quantum_fuzzy", "transition_smoothness"]
        - forward_transition.loc["classical_fuzzy", "transition_smoothness"]
    )
    rows.append(_hypothesis_row("H3", h3_gain > 0.02, h3_gain, "Smoother regime shifts under gradual emotional drift."))

    h4_gain = float(
        separability.loc["quantum_fuzzy", "temporal_separability_score"]
        - separability.loc["classical_fuzzy", "temporal_separability_score"]
    )
    rows.append(_hypothesis_row("H4", h4_gain > 0.02, h4_gain, "Better temporal state-space organization in clustering metrics."))

    predictive_gain = float(predictive.loc["quantum_fuzzy", "f1"] - predictive.loc["classical_fuzzy", "f1"])
    dynamic_gain = float(
        np.mean(
            [
                betrayal.loc["quantum_fuzzy", "relational_stability_index"] - betrayal.loc["classical_fuzzy", "relational_stability_index"],
                shocks.loc["quantum_fuzzy", "relational_stability_index"] - shocks.loc["classical_fuzzy", "relational_stability_index"],
                h4_gain,
            ]
        )
    )
    rows.append(_hypothesis_row("H5", dynamic_gain > predictive_gain, dynamic_gain - predictive_gain, "Dynamic-relational advantages exceed pointwise predictive gains."))
    return pd.DataFrame(rows)


def collect_primary_tables(
    predictive_outputs: Mapping[str, pd.DataFrame],
    scenario_outputs: Mapping[str, Mapping[str, object]],
) -> dict[str, pd.DataFrame]:
    return {
        "predictive_baseline": predictive_outputs["predictive_metrics"].copy(),
        "betrayal_recovery": scenario_outputs["betrayal_recovery"]["summary"],  # type: ignore[index]
        "coupling_sweep": scenario_outputs["coupling_sweep"]["summary"],  # type: ignore[index]
        "emotional_transition": scenario_outputs["emotional_transition"]["summary"],  # type: ignore[index]
        "relational_shocks": scenario_outputs["relational_shocks"]["summary"],  # type: ignore[index]
        "temporal_separability": scenario_outputs["temporal_separability"]["summary"],  # type: ignore[index]
    }


def _hypothesis_row(hypothesis_id: str, supported: bool, effect_size: float, interpretation: str) -> dict[str, object]:
    if np.isnan(effect_size):
        status = "inconclusive"
    else:
        status = "supported" if supported else "mixed_or_not_supported"
    return {
        "hypothesis": hypothesis_id,
        "status": status,
        "effect_size": float(effect_size),
        "interpretation": interpretation,
    }
