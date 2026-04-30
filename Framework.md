# Quantum-Fuzzy Framework

## 1. Visao Geral

Este documento consolida a implementacao tecnica completa das versoes v1 e v2 do benchmark Quantum-Fuzzy no repositorio.

Escopo coberto:

- arquitetura de codigo
- configuracao experimental
- modelagem fuzzy
- dinamica do Iterated Prisoner's Dilemma
- encoding quantico e extracao de features
- geracao de datasets
- treinamento do classificador da estrategia C
- metricas e relatorios da v1
- suite dinamica relacional da v2
- resultados reais das runs executadas
- reproducibilidade e validacao

Versoes documentadas:

- v1: benchmark preditivo original, identificado pelo epic `QF-BENCH-001`
- v2: extensao dinamica relacional, identificada pelo epic `QF-DYN-001`

Runs reais usadas nesta documentacao:

- v1 standalone: `data/results/qf_bench_v1_seed42_20260329_145602`
- v2 full suite: `data/results/qf_bench_v2_seed42_20260329_160212`

## 2. Estrutura do Projeto

Estrutura principal do repositorio:

```text
config/
  base.yaml
  fuzzy.yaml
  quantum.yaml
  benchmark.yaml
  predictive.yaml
  dynamic_tests.yaml
  coupling.yaml
  transition.yaml
  shocks.yaml
src/
  fuzzy/
  game/
  quantum/
  models/
  evaluators/
  scenarios/
  visualization/
  pipeline/
  utils/
tests/
reports/
```

Responsabilidades por camada:

- `config/`: toda a parametrizacao externa
- `src/fuzzy/`: funcoes de pertinencia, regras e inferencia Mamdani
- `src/game/`: payoff matrix, historico do episodio e atualizacao emocional
- `src/quantum/`: construcao de circuitos, encoding e medicao
- `src/models/`: baseline classico, baseline quantico e classificador
- `src/pipeline/`: orquestracao de benchmark, datasets e relatorios
- `src/evaluators/`: metricas preditivas, relacionais, temporais e de clustering
- `src/scenarios/`: cenarios dinamicos da v2
- `src/visualization/`: figuras geradas automaticamente
- `tests/`: testes unitarios e smoke tests de CLI

## 3. Dependencias e Ambiente

Dependencias travadas em `requirements.txt`:

- `numpy==2.4.4`
- `pandas==3.0.1`
- `scikit-learn==1.8.0`
- `matplotlib==3.10.8`
- `PyYAML==6.0.3`
- `qiskit==2.3.1`
- `qiskit-aer==0.17.2`
- `pytest==9.0.2`
- `pyarrow==23.0.1`
- `psutil==7.2.2`

Ambiente efetivamente usado nas runs:

- Python `3.12.3`
- Plataforma `Linux-6.17.0-19-generic-x86_64-with-glibc2.39`
- Execucao pela `.venv` local do projeto

Observacao operacional:

- o `python3` global da maquina nao possui todas as dependencias
- o interpretador correto para execucao reproduzivel e `.venv/bin/python`
- a RTX 5090 disponivel no ambiente nao foi necessaria nesta implementacao, porque o encoding usa 4 qubits e simulacao pequena em CPU

## 4. Implementacao v1

### 4.1 Objetivo da v1

A v1 implementa um benchmark comparativo entre:

- `Classical Fuzzy`
- `Quantum-Fuzzy`
- `Quantum-Fuzzy + classifier`

O objetivo e responder se a representacao quantum-fuzzy melhora a expressividade e o desempenho preditivo em relacao ao baseline fuzzy classico no IPD.

### 4.2 Configuracao Experimental da v1

Arquivos principais:

- `config/base.yaml`
- `config/fuzzy.yaml`
- `config/quantum.yaml`
- `config/benchmark.yaml`

Parametros centrais:

- seed global: `42`
- episodios preditivos por fonte: `1000`
- rodadas por episodio preditivo: `50`
- episodios de self-play comportamental: `120`
- rodadas por episodio de self-play: `50`
- payoff IPD: `T=5`, `R=3`, `P=1`, `S=0`
- threshold de cooperacao: `0.5`
- split do classificador: `GroupShuffleSplit` por episodio

Espaco inicial de estados emocionais:

- `trust`: `[0.25, 0.85]`
- `stress`: `[0.15, 0.75]`
- `empathy`: `[0.25, 0.85]`
- `frustration`: `[0.10, 0.65]`

### 4.3 Modelagem Emocional Fuzzy

Variaveis emocionais modeladas:

- `trust`
- `stress`
- `empathy`
- `frustration`

Cada variavel e normalizada em `[0, 1]`.

Conjuntos fuzzy por variavel:

- `low`
- `medium`
- `high`

Funcoes de pertinencia:

- `low`: trapezoidal `[0.0, 0.0, 0.2, 0.45]`
- `medium`: triangular `[0.2, 0.5, 0.8]`
- `high`: trapezoidal `[0.55, 0.8, 1.0, 1.0]`

Saidas fuzzy:

- `low`: triangular `[0.0, 0.0, 0.45]`
- `medium`: triangular `[0.2, 0.5, 0.8]`
- `high`: triangular `[0.55, 1.0, 1.0]`

Resolucao do universo fuzzy:

- `201` pontos

Implementacao:

- `src/fuzzy/membership.py`: triangulares e trapezoidais
- `src/fuzzy/inference.py`: inferencia Mamdani + defuzzificacao por centroide
- `src/fuzzy/rules.py`: base de regras

Base de regras implementada:

- `R1`: trust high AND empathy high -> cooperation high
- `R2`: stress high AND frustration high -> conflict high
- `R3`: trust low AND frustration high -> conflict high
- `R4`: empathy medium AND stress low -> cooperation medium
- `R5`: trust medium AND frustration medium -> cooperation medium
- `R6`: stress high AND empathy low -> conflict high
- `R7`: trust high AND stress low -> cooperation high
- `R8`: empathy high AND frustration low -> cooperation high
- `R9`: trust low AND stress medium -> conflict medium
- `R10`: frustration medium AND stress medium -> conflict medium

Regra de agregacao:

```text
activation(rule) = min(membership(antecedent_1), membership(antecedent_2), ...)
```

Defuzzificacao:

```text
score = sum(x * aggregated(x)) / sum(aggregated(x))
```

Score final fuzzy:

```text
final_score = clip(0.5 + 0.5 * (cooperation_score - conflict_score), 0, 1)
```

### 4.4 IPD e Atualizacao Emocional

O IPD e implementado em `src/game/ipd.py` e `src/game/payoff.py`.

Acoes:

- `C = cooperate`
- `D = defect`

Historico mantido por episodio:

- indice da rodada
- acoes anteriores de `A` e `B`
- payoff acumulado por agente
- contagem de cooperacao mutua
- contagem de defeccao mutua
- contagem de trocas de estrategia
- historico de acoes

Atualizacao emocional em `src/game/state_update.py`.

Flags de interacao calculadas por rodada:

- `mutual_cooperation`
- `mutual_defection`
- `betrayal`
- `self_defection`
- `other_defection`
- `reciprocity`
- `hostility`
- `conflict`

Equacoes de atualizacao:

```text
trust' =
  trust
  + trust_mutual_cooperation * mutual_cooperation
  - trust_betrayal_penalty * betrayal
  - trust_conflict_penalty * conflict

frustration' =
  frustration
  + frustration_betrayal * betrayal
  + frustration_conflict * conflict
  - frustration_relief * mutual_cooperation

stress' =
  stress
  + stress_conflict * conflict
  + stress_defection * other_defection
  - stress_relief * mutual_cooperation

empathy' =
  empathy
  + empathy_reciprocity * reciprocity
  + empathy_recovery * mutual_cooperation
  - empathy_hostility * hostility
```

Todos os valores sao truncados para `[0, 1]` com `clip01`.

Coeficientes da v1:

- `trust_mutual_cooperation = 0.09`
- `trust_betrayal_penalty = 0.12`
- `trust_conflict_penalty = 0.04`
- `frustration_betrayal = 0.15`
- `frustration_conflict = 0.09`
- `frustration_relief = 0.06`
- `stress_conflict = 0.10`
- `stress_defection = 0.05`
- `stress_relief = 0.08`
- `empathy_reciprocity = 0.07`
- `empathy_hostility = 0.10`
- `empathy_recovery = 0.03`

### 4.5 Modelo A: Classical Fuzzy

Implementacao em `src/models/baseline.py`, classe `ClassicalFuzzyDecisionModel`.

Sinal historico:

```text
history_signal =
  +0.55 se o outro cooperou na rodada anterior
  -0.65 se o outro defeccionou na rodada anterior
  +0.10 se o proprio agente cooperou na rodada anterior
  -0.05 se o proprio agente defeccionou na rodada anterior
  +0.75 * mutual_balance
  +0.20 * payoff_gap
```

Onde:

- `mutual_balance = (mutual_cooperation_count - mutual_defection_count) / rounds`
- `payoff_gap = (payoff_self - payoff_other) / rounds`

Logit de decisao:

```text
logit_classical = 4.0 * (fuzzy_final_score - threshold) + history_weight * history_signal
```

Probabilidade final:

```text
p(C) = sigmoid(logit_classical)
```

Decisao:

- deterministica se `stochastic=False`
- amostrada Bernoulli se `stochastic=True`

### 4.6 Modelo B: Quantum-Fuzzy

Implementacao em `src/models/baseline.py`, classe `QuantumFuzzyDecisionModel`.

#### 4.6.1 Encoding fuzzy -> quantico

Cada agente produz:

```text
cooperation_tendency = clip(0.65 * cooperation_score + 0.35 * final_score, 0, 1)
conflict_tendency   = clip(0.65 * conflict_score   + 0.35 * (1 - final_score), 0, 1)
```

Cada valor `mu` e convertido em angulo:

```text
theta(mu) = 2 * arcsin(sqrt(mu))
```

#### 4.6.2 Circuito quantico

Implementacao em `src/quantum/circuits.py`.

Qubits usados:

- qubit 0: cooperacao agente A
- qubit 1: conflito agente A
- qubit 2: cooperacao agente B
- qubit 3: conflito agente B

Inicializacao:

- `RY(theta(mu))` em cada qubit

Acoplamento quantico, se habilitado:

- `CRY(entanglement_angle * cooperative_cross, 0, 2)`
- `CRY(entanglement_angle * cooperative_cross, 2, 0)`
- `CRZ(entanglement_angle * conflict_cross, 1, 3)`
- `CRZ(entanglement_angle * conflict_cross, 3, 1)`

Com:

```text
entanglement_angle = pi * coupling_strength
cooperative_cross = (A.cooperation_tendency + B.cooperation_tendency) / 2
conflict_cross    = (A.conflict_tendency + B.conflict_tendency) / 2
```

Opcionalmente:

- `CX(0, 2)` e `CZ(1, 3)` se `use_discrete_entanglement=True`

Configuracao padrao da v1:

- `backend = statevector`
- `coupling_strength = 0.35`
- `use_entanglement = true`
- `use_discrete_entanglement = false`
- `local_weight = 1.15`
- `partner_weight = 0.55`
- `joint_weight = 0.65`
- `history_weight = 0.35`

#### 4.6.3 Medicao e features

Implementacao em `src/quantum/measurement.py`.

Features extraidas:

- `a_cooperation_active`
- `a_conflict_active`
- `b_cooperation_active`
- `b_conflict_active`
- `joint_cooperation`
- `joint_conflict`
- `z_a_cooperation`
- `z_a_conflict`
- `z_b_cooperation`
- `z_b_conflict`

Modo de medicao:

- `Statevector.from_instruction(circuit)` se `backend=statevector` ou `exact_statevector=true`
- `AerSimulator` por `shots` no caminho alternativo

#### 4.6.4 Score de decisao quantum-fuzzy

Raw score:

```text
raw_score =
  local_weight   * (own_coop - own_conflict)
  + partner_weight * (partner_coop - partner_conflict)
  + joint_weight * (joint_cooperation - joint_conflict)
  + 0.70 * (fuzzy_final_score - 0.5)
  + history_weight * history_signal
```

Probabilidade final:

```text
p(C) = sigmoid(raw_score)
```

### 4.7 Modelo C: Quantum-Fuzzy + Classifier

Implementacao em `src/models/classifier.py`.

Pipeline:

1. gerar dataset round-level a partir de `quantum_fuzzy`
2. extrair features classicas + quanticas + historicas
3. separar treino/validacao/teste por episodio
4. treinar candidatos
5. selecionar o melhor por `validation_f1`
6. usar o melhor modelo como politica no self-play e nas avaliacoes

Features do classificador:

- `trust`
- `stress`
- `empathy`
- `frustration`
- `fuzzy_coop_score`
- `fuzzy_conflict_score`
- `quantum_feature_1`
- `quantum_feature_2`
- `quantum_partner_feature_1`
- `quantum_partner_feature_2`
- `quantum_joint_cooperation`
- `quantum_joint_conflict`
- `previous_action_self_numeric`
- `previous_action_other_numeric`
- `cumulative_payoff`
- `mutual_cooperation_count`
- `mutual_defection_count`
- `round_progress`

Modelos candidatos:

- `logistic_regression`
- `random_forest`
- `gradient_boosting`

Split:

- `test_size = 0.2`
- `validation_size = 0.2`
- `GroupShuffleSplit` por `episode_id`

Modelo vencedor na run real da v1:

- `gradient_boosting`

### 4.8 Geracao de Dataset na v1

Implementacoes centrais:

- `src/pipeline/simulate.py`
- `src/pipeline/build_dataset.py`

Fontes geradas:

- `classical_fuzzy`
- `quantum_fuzzy`
- `quantum_fuzzy_uncoupled`

Granularidades exportadas:

- pair-round raw records
- round-level dataset
- episode-level dataset

Campos relevantes por linha round-level:

- ids: `source_strategy`, `episode_id`, `round_id`, `agent_id`
- estado emocional: `trust`, `stress`, `empathy`, `frustration`
- estado atualizado: `updated_trust`, `updated_stress`, `updated_empathy`, `updated_frustration`
- features fuzzy: `fuzzy_coop_score`, `fuzzy_conflict_score`
- features quanticas: `quantum_feature_1`, `quantum_feature_2`, `quantum_partner_feature_1`, `quantum_partner_feature_2`, `quantum_joint_cooperation`, `quantum_joint_conflict`
- historico: acoes anteriores, payoff acumulado, contagens de cooperacao e conflito
- saidas: `cooperation_probability`, `current_action`, `next_action`, `final_episode_outcome`
- previsoes auxiliares: probabilidades e acoes dos modelos classico, quantico e quantico sem acoplamento

Tamanho do dataset da run real da v1:

- `300000` linhas round-level
- `6000` linhas episode-level

### 4.9 Avaliacao da v1

Implementacao principal em `src/models/evaluation.py`.

Metricas preditivas:

- `accuracy`
- `precision`
- `recall`
- `f1`
- `roc_auc`

Metricas comportamentais:

- `cooperation_rate`
- `mean_average_payoff`
- `strategy_changes`
- `stabilization_time`
- `persistent_conflict_frequency`

Analises adicionais:

- separabilidade Fisher-like
- sensibilidade a perturbacoes emocionais
- robustez por seed
- custo computacional
- ablacacao acoplada vs nao acoplada

### 4.10 Artefatos Exportados na v1

Script principal:

```bash
.venv/bin/python -m src.pipeline.run_benchmark
```

Artefatos principais por run:

- `config_snapshot.yaml`
- `raw/pair_round_records.csv|parquet`
- `processed/round_level_dataset.csv|parquet`
- `processed/episode_level_dataset.csv|parquet`
- `processed/self_play_rounds.csv`
- `results/predictive_metrics.csv`
- `results/predictive_metrics_by_source.csv`
- `results/behavior_summary.csv`
- `results/behavior_summary_all.csv`
- `results/classifier_metrics.csv`
- `results/sensitivity_metrics.csv`
- `results/separability_metrics.csv`
- `results/cost_metrics.csv`
- `results/coupling_ablation_predictive.csv`
- `results/coupling_ablation_behavior.csv`
- `results/robustness_by_seed.csv`
- `figures/membership_functions.png`
- `figures/predictive_metrics.png`
- `figures/roc_curves.png`
- `figures/behavior_boxplots.png`
- `figures/sensitivity_curves.png`

### 4.11 Resultados Reais da v1

Run usada:

- `data/results/qf_bench_v1_seed42_20260329_145602`

#### 4.11.1 Benchmark preditivo principal

| Estrategia | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical Fuzzy | 0.7647 | 0.8398 | 0.7780 | 0.8077 | 0.7936 |
| Quantum-Fuzzy | 0.7710 | 0.8224 | 0.8156 | 0.8190 | 0.7944 |
| Quantum-Fuzzy + classifier | 0.7696 | 0.8219 | 0.8137 | 0.8178 | 0.7940 |

Leitura:

- melhor `F1` principal: `Quantum-Fuzzy`
- ganho sobre o baseline classico: pequeno, mas positivo

#### 4.11.2 Benchmark por fonte

Melhores resultados de `F1` por fonte:

- `classical_fuzzy_generated`: `Quantum-Fuzzy`, `F1 = 0.4567`
- `quantum_fuzzy_generated`: `Quantum-Fuzzy`, `F1 = 0.8190`
- `quantum_fuzzy_uncoupled_generated`: `Quantum-Fuzzy`, `F1 = 0.6391`

#### 4.11.3 Comportamento emergente

| Estrategia | Cooperation | Mean payoff | Strategy changes | Stabilization | Persistent conflict |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical Fuzzy | 0.3942 | 2.0058 | 20.9125 | 34.8417 | 0.3883 |
| Quantum-Fuzzy | 0.5790 | 2.3403 | 17.3958 | 28.2083 | 0.2387 |
| Quantum-Fuzzy + classifier | 0.6567 | 2.4853 | 16.4375 | 25.4167 | 0.1713 |

Leitura:

- `Quantum-Fuzzy + classifier` foi o melhor comportamento no IPD
- `Quantum-Fuzzy` tambem superou claramente o baseline classico

#### 4.11.4 Ablacao de acoplamento

Predicao no dataset principal:

- `Quantum-Fuzzy`: `F1 = 0.8190`
- `Quantum-Fuzzy sem acoplamento`: `F1 = 0.8088`

Comportamento:

- `Quantum-Fuzzy`: cooperacao `0.5790`, payoff `2.3403`, conflito `0.2387`
- `Quantum-Fuzzy sem acoplamento`: cooperacao `0.3605`, payoff `1.9032`, conflito `0.4573`

Leitura:

- o efeito de acoplamento foi muito mais forte no comportamento do que na metrica preditiva

#### 4.11.5 Sensibilidade a perturbacoes

Agregado sobre `epsilon = 0.02, 0.05, 0.10, 0.15`:

- `Classical Fuzzy`: mean probability shift `0.00361`, flip rate `0.01042`
- `Quantum-Fuzzy`: mean probability shift `0.00308`, flip rate `0.00000`
- `Quantum-Fuzzy sem acoplamento`: mean probability shift `0.00444`, flip rate `0.00729`
- `Quantum-Fuzzy + classifier`: mean probability shift `0.00730`, flip rate `0.00938`

Leitura:

- a run nao sustentou a hipotese de maior sensibilidade do quantico
- o modelo quantico acoplado foi o mais estavel localmente

#### 4.11.6 Separabilidade

| Dataset | Estrategia | Fisher separability |
| --- | --- | ---: |
| quantum_fuzzy_generated | Classical Fuzzy | 0.7033 |
| quantum_fuzzy_generated | Quantum-Fuzzy | 0.7567 |
| quantum_fuzzy_uncoupled_generated | Quantum-Fuzzy sem acoplamento | 0.4743 |

Leitura:

- a separabilidade do modelo quantico acoplado foi melhor que a do classico

#### 4.11.7 Robustez por seed

Leitura agregada sobre `42`, `99` e `202`:

- `Classical Fuzzy`: cooperacao em torno de `0.39`, payoff em torno de `2.00`
- `Quantum-Fuzzy`: cooperacao entre `0.61` e `0.65`, payoff entre `2.40` e `2.47`
- `Quantum-Fuzzy + classifier`: cooperacao entre `0.62` e `0.66`, payoff entre `2.42` e `2.49`
- `Quantum-Fuzzy sem acoplamento`: proximo ou abaixo do baseline classico

#### 4.11.8 Custo computacional

| Estrategia | Tempo total (s) | s/episodio | s/rodada | Peak Python memory (MB) | Relative time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical Fuzzy | 278.31 | 0.2485 | 0.00497 | 485.64 | 1.0000 |
| Quantum-Fuzzy | 289.98 | 0.2589 | 0.00518 | 484.36 | 1.0419 |
| Quantum-Fuzzy + classifier | 53.59 | 0.4466 | 0.00893 | 77.65 | 0.1925 |
| Quantum-Fuzzy sem acoplamento | 278.60 | 0.2488 | 0.00497 | 485.16 | 1.0011 |

Leitura:

- o custo extra do `Quantum-Fuzzy` foi de cerca de `4.2%` em tempo total
- o custo de memoria entre classico e quantico foi muito parecido

## 5. Implementacao v2

### 5.1 Objetivo da v2

A v2 preserva o benchmark preditivo da v1, mas reposiciona a avaliacao para testar se o framework modela melhor dinamicas emocionais interdependentes.

Pergunta central da v2:

- o Quantum-Fuzzy representa melhor acoplamento, ruptura, recuperacao, robustez e transicoes graduais entre regimes relacionais?

### 5.2 Configuracao da v2

Arquivos adicionais:

- `config/predictive.yaml`
- `config/dynamic_tests.yaml`
- `config/coupling.yaml`
- `config/transition.yaml`
- `config/shocks.yaml`

Parametros centrais da suite dinamica:

- `betrayal_recovery`: `120` episodios, `50` rodadas, traicao em `round 16`, `recovery_window 12`
- `coupling_sweep`: `90` episodios por condicao, niveis `zero`, `low=0.2`, `medium=0.45`, `high=0.75`
- `emotional_transition`: `100` episodios, drift progressivo com trajetorias direta e reversa
- `relational_shocks`: `100` episodios, choques em rounds `12`, `20`, `31`, `38`
- `temporal_separability`: `100` episodios, `window_size=5`, `step_size=3`, `n_clusters=5`

### 5.3 Nova Arquitetura da v2

Entry point principal:

```bash
.venv/bin/python -m src.pipeline.run_dynamic_suite
```

Pipeline de alto nivel:

1. carregar configuracao completa
2. executar a baseline preditiva v1 dentro de `predictive_baseline/`
3. preparar a stack de metodos A/B/C para a suite dinamica
4. executar os 5 cenarios dinamicos
5. computar metricas relacionais, temporais e estruturais
6. gerar tabelas CSV, figuras e relatorio markdown consolidado

Arquivos principais da v2:

- `src/pipeline/run_dynamic_suite.py`
- `src/scenarios/common.py`
- `src/scenarios/betrayal_recovery.py`
- `src/scenarios/coupling_sweep.py`
- `src/scenarios/emotional_transition.py`
- `src/scenarios/relational_shocks.py`
- `src/scenarios/temporal_separability.py`
- `src/evaluators/relational_metrics.py`
- `src/evaluators/temporal_metrics.py`
- `src/evaluators/clustering_metrics.py`
- `src/pipeline/export_reports.py`
- `src/pipeline/summarize_results.py`

### 5.4 Motor Dinamico Compartilhado

Implementado em `src/scenarios/common.py`.

Capacidades:

- simulacao multi-fase por episodio
- hooks de pre-decisao
- hooks de sobrescrita de acao
- hooks de pos-atualizacao
- variacao de acoplamento
- drift emocional progressivo
- choques exogenos
- logging detalhado por rodada

Campos logados por rodada na v2:

- ids: `scenario`, `strategy`, `episode_id`, `round_id`
- fase: `phase`
- acoplamento: `coupling_label`, `coupling_strength`
- eventos: `event_markers` e `event_*`
- estado emocional pre e pos de `A` e `B`
- `probability_a`, `probability_b`
- `action_a`, `action_b`
- `payoff_a`, `payoff_b`
- historico acumulado
- features fuzzy
- features quanticas
- `regime_label`

Rotulacao de regime implementada:

- `cooperative_stable`
- `retaliatory`
- `unstable`
- `persistent_conflict`
- `delayed_recovery`

### 5.5 Cenarios da v2

#### 5.5.1 Teste 1: Recuperacao apos traicao

Implementacao:

- `src/scenarios/betrayal_recovery.py`

Logica:

- fase 1: cooperacao inicial
- fase 2: traicao unilateral induzida
- fase 3: janela de recuperacao

Override explicito de acao na rodada de traicao:

- `A = D`
- `B = C`

Metricas:

- `recovery_time`
- `collapse_rate`
- `post_betrayal_payoff`
- `trust_drop`
- `frustration_rise`
- `betrayal_impact_depth`
- `stabilization_rounds_after_betrayal`
- `relational_stability_index`

Figura:

- `recovery_trajectories.png`

#### 5.5.2 Teste 2: Dependencia entre agentes

Implementacao:

- `src/scenarios/coupling_sweep.py`

Niveis:

- `zero`
- `low`
- `medium`
- `high`

Metricas:

- `mutual_cooperation_rate`
- `defection_cascade_frequency`
- `synchronization_rate`
- `system_stability`
- `mean_average_payoff`
- `alignment_persistence`

Figura:

- `coupling_trends.png`

#### 5.5.3 Teste 3: Transicao de regime emocional

Implementacao:

- `src/scenarios/emotional_transition.py`

Logica:

- trajetoria `forward` com trust alta -> baixa e frustration baixa -> alta
- trajetoria `reverse` para histerese
- drift aplicado como mistura entre estado atual e alvo agendado

Metricas:

- `transition_point`
- `transition_smoothness`
- `ambiguous_zone_width`
- `regime_dwell_time`
- `stability_before_transition`
- `stability_after_transition`
- `hysteresis_index`

Figuras:

- `transition_curves.png`
- `transition_heatmap.png`

#### 5.5.4 Teste 4: Robustez relacional

Implementacao:

- `src/scenarios/relational_shocks.py`

Choques configurados:

- `round 12`: `frustration_spike`, magnitude `0.28`, alvo `both`
- `round 20`: `trust_drop`, magnitude `0.22`, alvo `both`
- `round 31`: `exogenous_defection`, magnitude `1.0`, duracao `2`, alvo `A`
- `round 38`: `internal_noise`, magnitude `0.10`, alvo `both`

Metricas:

- `resilience_score`
- `robustness_of_bond`
- `recovery_time`
- `shock_effect_duration`
- `return_to_cooperative_probability`
- `post_shock_payoff`
- `cooperation_drop`
- `relational_stability_index`

Figura:

- `shock_recovery.png`

#### 5.5.5 Teste 5: Separabilidade temporal

Implementacao:

- `src/scenarios/temporal_separability.py`
- `src/evaluators/clustering_metrics.py`

Regimes sinteticos usados:

- `cooperative_stable`
- `retaliatory`
- `unstable`
- `persistent_conflict`
- `delayed_recovery`

Janela temporal:

- tamanho `5`
- passo `3`

Clustering:

- metodo `kmeans`
- `n_clusters = 5`
- projecao PCA 2D/3D para visualizacao

Metricas:

- `silhouette_score`
- `clustering_quality`
- `inter_regime_distance`
- `intraregime_compactness`
- `temporal_separability_score`
- `cluster_stability`
- `distinguishability`

Figura:

- `cluster_projection.png`

### 5.6 Avaliadores e Relatorio Consolidado da v2

Implementacoes:

- `src/evaluators/predictive_metrics.py`
- `src/pipeline/export_reports.py`
- `src/pipeline/summarize_results.py`

Funcoes centrais:

- carregar a baseline v1 dentro da suite
- montar tabelas principais por cenario
- avaliar hipoteses `H1` a `H5`
- gerar `dynamic_relational_report.md`
- gerar uma copia em `reports/qf_dynamic_relational_latest.md`

Hipoteses avaliadas automaticamente:

- `H1`: efeito do acoplamento
- `H2`: ruptura e recuperacao apos traicao
- `H3`: transicoes sob drift emocional
- `H4`: organizacao temporal do espaco de estados
- `H5`: vantagem mais forte em dinamica do que em predicao ponto a ponto

## 6. Resultados Reais da v2

Run usada:

- `data/results/qf_bench_v2_seed42_20260329_160212`

Resumo da run:

- baseline preditiva v1 aninhada dentro da run
- 5 cenarios dinamicos executados
- 6 figuras geradas
- relatorio consolidado em markdown exportado com sucesso

### 6.1 Benchmark preditivo preservado

| Estrategia | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical Fuzzy | 0.7647 | 0.8398 | 0.7780 | 0.8077 | 0.7936 |
| Quantum-Fuzzy | 0.7710 | 0.8224 | 0.8156 | 0.8190 | 0.7944 |
| Quantum-Fuzzy + classifier | 0.7696 | 0.8219 | 0.8137 | 0.8178 | 0.7940 |

Leitura:

- a superioridade preditiva do quantum existe, mas continua modesta

### 6.2 Recuperacao apos traicao

| Estrategia | Recovery time | Collapse rate | Post-betrayal payoff | Relational stability |
| --- | ---: | ---: | ---: | ---: |
| Classical Fuzzy | 5.9068 | 0.3247 | 2.1236 | 0.4840 |
| Quantum-Fuzzy | 2.2833 | 0.0510 | 2.7735 | 0.7554 |
| Quantum-Fuzzy + classifier | 1.4250 | 0.0283 | 2.8207 | 0.7800 |

Leitura:

- forte vantagem do Quantum-Fuzzy e, sobretudo, do classificador

### 6.3 Sweep de acoplamento

Resultados centrais:

- `Quantum-Fuzzy`: mutual cooperation `0.1911` em `zero` e `0.5500` em `high`
- `Quantum-Fuzzy + classifier`: mutual cooperation `0.2427` em `zero` e `0.5249` em `high`
- `Classical Fuzzy`: praticamente estavel, sem efeito relevante do sweep

Leitura:

- H1 foi suportada com forca

### 6.4 Transicao de regime emocional

Resultados centrais:

- `Classical Fuzzy`, forward: `transition_point = 17.18`, `smoothness = 0.9606`
- `Quantum-Fuzzy`, forward: `transition_point = 41.70`, `smoothness = 0.9530`
- `Quantum-Fuzzy + classifier`, forward: `transition_point = 41.25`, `smoothness = 0.9559`

Leitura:

- os modelos quanticos sustentam cooperacao mais tempo
- a zona ambigua e menor nos quanticos
- a suavidade nao foi melhor que a classica

### 6.5 Robustez relacional

| Estrategia | Resilience score | Recovery time | Return to cooperation | Mean payoff | Relational stability |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical Fuzzy | 0.0466 | 7.9596 | 0.1097 | 1.8432 | 0.4136 |
| Quantum-Fuzzy | 0.2256 | 2.7576 | 0.4992 | 2.5321 | 0.6506 |
| Quantum-Fuzzy + classifier | 0.2077 | 2.5455 | 0.4505 | 2.4249 | 0.6203 |

Leitura:

- o classico tem dificuldade real de recuperar vinculo cooperativo apos choque
- o quantum foi claramente melhor em resiliencia

### 6.6 Separabilidade temporal

| Estrategia | Silhouette | Temporal separability | Cluster stability | Distinguishability |
| --- | ---: | ---: | ---: | ---: |
| Classical Fuzzy | 0.2960 | 0.6533 | 0.4843 | 2.2068 |
| Quantum-Fuzzy | 0.2707 | 0.6118 | 0.4626 | 2.2600 |
| Quantum-Fuzzy + classifier | 0.2690 | 0.6202 | 0.4677 | 2.3058 |

Leitura:

- nesta run, H4 nao foi suportada
- o classico venceu na metrica composta de separabilidade temporal

### 6.7 Sintese automatica por hipotese

| Hipotese | Status | Effect size |
| --- | --- | ---: |
| H1 | supported | 0.3589 |
| H2 | supported | 0.2737 |
| H3 | mixed_or_not_supported | -0.0076 |
| H4 | mixed_or_not_supported | -0.0415 |
| H5 | supported | 0.1444 |

Leitura consolidada:

- suportadas: `H1`, `H2`, `H5`
- mistas ou nao suportadas: `H3`, `H4`

## 7. Reprodutibilidade

Comandos de reproducao:

```bash
# benchmark v1
.venv/bin/python -m src.pipeline.run_benchmark

# suite completa v2
.venv/bin/python -m src.pipeline.run_dynamic_suite

# testes
.venv/bin/pytest -q
```

Estado atual dos testes:

- `7 passed`

Cobertura funcional atual:

- sanidade de funcoes de pertinencia
- sanidade do motor fuzzy
- sanidade da atualizacao emocional
- monotonicidade basica do encoding quantico
- smoke test do CLI completo da v1
- smoke test do CLI completo da v2

## 8. Leitura Final do Framework

O estado atual do repositorio sustenta duas conclusoes principais.

Conclusao 1:

- a v1 foi bem-sucedida como benchmark comparativo reproduzivel entre baseline classico, quantum-fuzzy e quantum-fuzzy + classifier

Conclusao 2:

- a v2 mostrou que o maior valor do framework nao esta em um ganho grande de classificacao, e sim em modelar melhor dinamicas relacionais em cenarios de acoplamento, traicao, recuperacao e choques

Em outras palavras:

- menos "melhor classificador"
- mais "melhor modelador de dinamicas emocionais interdependentes"

## 9. Arquivos Mais Importantes

Codigo:

- `src/pipeline/run_benchmark.py`
- `src/pipeline/run_dynamic_suite.py`
- `src/models/baseline.py`
- `src/models/classifier.py`
- `src/fuzzy/inference.py`
- `src/fuzzy/rules.py`
- `src/quantum/circuits.py`
- `src/quantum/measurement.py`
- `src/scenarios/common.py`
- `src/evaluators/relational_metrics.py`
- `src/evaluators/temporal_metrics.py`
- `src/evaluators/clustering_metrics.py`

Documentacao e relatorios:

- `README.md`
- `Resultados.md`
- `Framework.md`
- `data/results/qf_bench_v1_seed42_20260329_145602/`
- `data/results/qf_bench_v2_seed42_20260329_160212/`
- `reports/qf_dynamic_relational_latest.md`
