from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

from src.utils.io import save_text


def write_consolidated_report(
    report_path: str | Path,
    predictive_run_dir: str | Path,
    predictive_outputs: Mapping[str, pd.DataFrame],
    primary_tables: Mapping[str, pd.DataFrame],
    hypothesis_df: pd.DataFrame,
    figure_paths: list[str],
) -> str:
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    sections = [
        "# Quantum-Fuzzy Dynamic Relational Benchmark v2",
        "",
        "## Framing Experimental",
        "O benchmark preditivo foi preservado como baseline e complementado por cinco testes dinâmicos voltados a interdependência, ruptura, recuperação, transições graduais e organização temporal dos regimes comportamentais.",
        "",
        f"- Baseline preditiva: `{predictive_run_dir}`",
        f"- Figuras geradas: {len(figure_paths)}",
        "",
        "## Tabela 1 — Benchmark Preditivo Preservado",
        _markdown_table(primary_tables["predictive_baseline"]),
        "",
        "## Tabela 2 — Recuperação Após Traição",
        _markdown_table(primary_tables["betrayal_recovery"]),
        "",
        "## Tabela 3 — Sweep de Acoplamento",
        _markdown_table(primary_tables["coupling_sweep"]),
        "",
        "## Tabela 4 — Transição de Regime Emocional",
        _markdown_table(primary_tables["emotional_transition"]),
        "",
        "## Tabela 5 — Robustez Relacional",
        _markdown_table(primary_tables["relational_shocks"]),
        "",
        "## Tabela 6 — Separabilidade Temporal",
        _markdown_table(primary_tables["temporal_separability"]),
        "",
        "## Hipóteses",
        _hypothesis_markdown(hypothesis_df),
        "",
        "## Figuras",
        *[f"- `{path}`" for path in figure_paths],
        "",
        "## Interpretação",
        _interpretation_text(hypothesis_df),
    ]
    content = "\n".join(sections).strip() + "\n"
    save_text(content, report_path)
    return content


def _markdown_table(dataframe: pd.DataFrame, max_rows: int = 12) -> str:
    if dataframe.empty:
        return "_sem dados_"
    frame = dataframe.head(max_rows).copy()
    columns = list(frame.columns)
    lines = [
        "|" + "|".join(columns) + "|",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("|" + "|".join(values) + "|")
    return "\n".join(lines)


def _hypothesis_markdown(hypothesis_df: pd.DataFrame) -> str:
    lines = []
    for _, row in hypothesis_df.iterrows():
        lines.append(f"- `{row['hypothesis']}`: {row['status']} (effect={row['effect_size']:.4f}) — {row['interpretation']}")
    return "\n".join(lines)


def _interpretation_text(hypothesis_df: pd.DataFrame) -> str:
    supported = hypothesis_df[hypothesis_df["status"] == "supported"]["hypothesis"].tolist()
    mixed = hypothesis_df[hypothesis_df["status"] != "supported"]["hypothesis"].tolist()
    supported_text = ", ".join(supported) if supported else "nenhuma"
    mixed_text = ", ".join(mixed) if mixed else "nenhuma"
    return (
        f"As evidências favorecem principalmente {supported_text}. "
        f"As hipóteses restantes ficaram mistas ou inconclusivas em {mixed_text}, o que mantém o reposicionamento do trabalho como benchmark comparativo orientado a expressividade dinâmica, não a dominância universal."
    )
