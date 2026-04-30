# Resultados da Run Completa v2

## Execução

- Data da execução: `29 de março de 2026`
- Comando: `.venv/bin/python -m src.pipeline.run_dynamic_suite`
- Seed: `42`
- Diretório da run: `data/results/qf_bench_v2_seed42_20260329_160212/`
- Relatório consolidado exportado: `data/results/qf_bench_v2_seed42_20260329_160212/reports/dynamic_relational_report.md`
- Baseline preditiva preservada em: `data/results/qf_bench_v2_seed42_20260329_160212/predictive_baseline/qf_bench_v1_seed42_20260329_160212/`
- Figuras geradas automaticamente: `6`

## Framing Experimental

Esta versão mantém o benchmark preditivo original como baseline, mas amplia a avaliação para cinco testes dinâmicos orientados a comportamento relacional:

1. recuperação após traição
2. dependência entre agentes via sweep de acoplamento
3. transição gradual de regime emocional
4. robustez relacional sob choques
5. separabilidade temporal de regimes comportamentais

A leitura da run foi organizada para responder se o framework Quantum-Fuzzy é mais expressivo principalmente em dinâmica relacional e interdependência, e não apenas em predição ponto a ponto.

## Benchmark Preditivo Preservado

Dataset principal de avaliação: `quantum_fuzzy_generated`

| Estratégia | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical Fuzzy | 0.7647 | 0.8398 | 0.7780 | 0.8077 | 0.7936 |
| Quantum-Fuzzy | 0.7710 | 0.8224 | 0.8156 | 0.8190 | 0.7944 |
| Quantum-Fuzzy + classifier | 0.7696 | 0.8219 | 0.8137 | 0.8178 | 0.7940 |

Leitura:

- O ganho preditivo existe, mas é pequeno.
- `Quantum-Fuzzy` foi o melhor no benchmark principal.
- `Quantum-Fuzzy + classifier` ficou praticamente empatado com `Quantum-Fuzzy`.
- A run reforça que a vantagem do framework não está centrada em maximizar uma métrica de classificação isolada.

## Resultados Dinâmicos

### 1. Recuperação Após Traição

| Estratégia | Recovery time | Collapse rate | Post-betrayal payoff | Relational stability |
| --- | ---: | ---: | ---: | ---: |
| Classical Fuzzy | 5.9068 | 0.3247 | 2.1236 | 0.4840 |
| Quantum-Fuzzy | 2.2833 | 0.0510 | 2.7735 | 0.7554 |
| Quantum-Fuzzy + classifier | 1.4250 | 0.0283 | 2.8207 | 0.7800 |

Leitura:

- O baseline clássico entra em colapso relacional com muito mais frequência.
- `Quantum-Fuzzy` e `Quantum-Fuzzy + classifier` recuperam cooperação de forma substancialmente mais rápida.
- O classificador foi o melhor método no cenário de recuperação, com menor profundidade de ruptura e maior estabilidade relacional.

### 2. Dependência Entre Agentes e Sweep de Acoplamento

Valores centrais do sweep:

| Estratégia | Coupling | Mutual cooperation | System stability | Mean payoff |
| --- | --- | ---: | ---: | ---: |
| Classical Fuzzy | zero | 0.1738 | 0.7784 | 1.9972 |
| Classical Fuzzy | high | 0.1707 | 0.7820 | 2.0133 |
| Quantum-Fuzzy | zero | 0.1911 | 0.8236 | 1.9342 |
| Quantum-Fuzzy | high | 0.5500 | 0.8709 | 2.6213 |
| Quantum-Fuzzy + classifier | zero | 0.2427 | 0.8089 | 2.1107 |
| Quantum-Fuzzy + classifier | high | 0.5249 | 0.8618 | 2.5934 |

Leitura:

- O acoplamento quase não muda o baseline clássico.
- No `Quantum-Fuzzy`, o salto de `mutual_cooperation_rate` de `0.1911` para `0.5500` é grande.
- No `Quantum-Fuzzy + classifier`, o efeito também é forte: `0.2427` para `0.5249`.
- O acoplamento aparece como componente central da expressividade do framework em dinâmica relacional.

### 3. Transição de Regime Emocional

Resumo das transições:

| Estratégia | Direção | Transition point | Smoothness | Ambiguous zone | Hysteresis |
| --- | --- | ---: | ---: | ---: | ---: |
| Classical Fuzzy | forward | 17.18 | 0.9606 | 0.6204 | -16.80 |
| Quantum-Fuzzy | forward | 41.70 | 0.9530 | 0.2010 | -34.80 |
| Quantum-Fuzzy + classifier | forward | 41.25 | 0.9559 | 0.1802 | -37.61 |

Leitura:

- Os métodos quânticos sustentam cooperação por muito mais tempo antes da transição.
- A zona ambígua fica muito mais estreita nos métodos quânticos.
- A `transition_smoothness`, porém, ficou ligeiramente abaixo do clássico.
- O resultado é metodologicamente interessante, mas não sustenta uma vitória limpa para H3.

### 4. Robustez Relacional Sob Choques

| Estratégia | Resilience score | Recovery time | Return to cooperation | Mean payoff | Relational stability |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical Fuzzy | 0.0466 | 7.9596 | 0.1097 | 1.8432 | 0.4136 |
| Quantum-Fuzzy | 0.2256 | 2.7576 | 0.4992 | 2.5321 | 0.6506 |
| Quantum-Fuzzy + classifier | 0.2077 | 2.5455 | 0.4505 | 2.4249 | 0.6203 |

Leitura:

- O baseline clássico sofre muito mais com os choques e demora bem mais para voltar ao regime cooperativo.
- `Quantum-Fuzzy` foi o melhor em resiliência geral.
- `Quantum-Fuzzy + classifier` ficou próximo, também com clara vantagem sobre o clássico.

### 5. Separabilidade Temporal

| Estratégia | Silhouette | Temporal separability | Cluster stability | Distinguishability |
| --- | ---: | ---: | ---: | ---: |
| Classical Fuzzy | 0.2960 | 0.6533 | 0.4843 | 2.2068 |
| Quantum-Fuzzy | 0.2707 | 0.6118 | 0.4626 | 2.2600 |
| Quantum-Fuzzy + classifier | 0.2690 | 0.6202 | 0.4677 | 2.3058 |

Leitura:

- Nesta run, o clássico ficou ligeiramente à frente na métrica composta de separabilidade temporal.
- Os métodos quânticos tiveram maior `distinguishability`, mas perderam em `silhouette` e no score agregado.
- H4, portanto, não foi suportada nesta execução.

## Síntese por Hipótese

| Hipótese | Status | Effect size | Interpretação |
| --- | --- | ---: | --- |
| H1 | supported | 0.3589 | O acoplamento melhora fortemente a dinâmica relacional no Quantum-Fuzzy |
| H2 | supported | 0.2737 | O modelo quântico representa melhor ruptura e recuperação após traição |
| H3 | mixed_or_not_supported | -0.0076 | As transições quânticas são diferentes, mas não mais suaves na métrica usada |
| H4 | mixed_or_not_supported | -0.0415 | A separabilidade temporal não favoreceu o Quantum-Fuzzy nesta run |
| H5 | supported | 0.1444 | Os ganhos aparecem mais forte em dinâmica relacional do que em predição ponto a ponto |

## Discussão

Esta execução completa apoia a narrativa central da v2:

- o ganho do framework aparece com mais força em `acoplamento`, `ruptura`, `recuperação` e `robustez relacional`
- a vantagem preditiva existe, mas é pequena
- os resultados continuam mistos em parte da análise temporal mais estrutural

Ou seja, a formulação mais defensável do trabalho após esta run é:

> O Quantum-Fuzzy não se destaca principalmente como classificador superior, e sim como modelador mais expressivo de dinâmicas emocionais interdependentes em cenários relacionais do IPD.

## Artefatos Principais

- `data/results/qf_bench_v2_seed42_20260329_160212/reports/dynamic_relational_report.md`
- `data/results/qf_bench_v2_seed42_20260329_160212/results/hypothesis_assessment.csv`
- `data/results/qf_bench_v2_seed42_20260329_160212/results/betrayal_recovery_summary.csv`
- `data/results/qf_bench_v2_seed42_20260329_160212/results/coupling_sweep_summary.csv`
- `data/results/qf_bench_v2_seed42_20260329_160212/results/emotional_transition_summary.csv`
- `data/results/qf_bench_v2_seed42_20260329_160212/results/relational_shocks_summary.csv`
- `data/results/qf_bench_v2_seed42_20260329_160212/results/temporal_separability_summary.csv`
- `data/results/qf_bench_v2_seed42_20260329_160212/figures/`
