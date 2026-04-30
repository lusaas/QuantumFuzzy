# Quantum-Fuzzy Dynamic Relational Benchmark v2

## Framing Experimental
O benchmark preditivo foi preservado como baseline e complementado por cinco testes dinâmicos voltados a interdependência, ruptura, recuperação, transições graduais e organização temporal dos regimes comportamentais.

- Baseline preditiva: `data/results/qf_bench_v2_seed42_20260329_160212/predictive_baseline/qf_bench_v1_seed42_20260329_160212`
- Figuras geradas: 6

## Tabela 1 — Benchmark Preditivo Preservado
|evaluation_dataset|strategy|accuracy|precision|recall|f1|roc_auc|
|---|---|---|---|---|---|---|
|quantum_fuzzy_generated|classical_fuzzy|0.7647|0.8398|0.7780|0.8077|0.7936|
|quantum_fuzzy_generated|quantum_fuzzy|0.7710|0.8224|0.8156|0.8190|0.7944|
|quantum_fuzzy_generated|quantum_fuzzy_classifier|0.7696|0.8219|0.8137|0.8178|0.7940|

## Tabela 2 — Recuperação Após Traição
|scenario|strategy|episode_id|recovery_time|collapse_rate|permanent_collapse|post_betrayal_payoff|trust_drop|frustration_rise|betrayal_impact_depth|stabilization_rounds_after_betrayal|cooperation_rate|mutual_cooperation_rate|mean_average_payoff|conflict_persistence|strategy_switching_rate|synchronization_rate|alignment_persistence|relational_stability_index|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|betrayal_recovery|classical_fuzzy|59.5000|5.9068|0.3247|0.0000|2.1236|0.0583|0.0537|0.7660|26.1583|0.4978|0.2660|2.2275|0.2703|0.4457|0.5363|0.1170|0.4840|
|betrayal_recovery|quantum_fuzzy|59.5000|2.2833|0.0510|0.0000|2.7735|0.0585|0.0708|0.3688|7.1833|0.8140|0.6763|2.7657|0.0483|0.2642|0.7247|0.1952|0.7554|
|betrayal_recovery|quantum_fuzzy_classifier|59.5000|1.4250|0.0283|0.0000|2.8207|0.0600|0.0747|0.3292|6.2917|0.8438|0.7150|2.8162|0.0275|0.2517|0.7425|0.2088|0.7800|

## Tabela 3 — Sweep de Acoplamento
|scenario|strategy|coupling_label|episode_id|mutual_cooperation_rate|defection_cascade_frequency|synchronization_rate|system_stability|mean_average_payoff|alignment_persistence|
|---|---|---|---|---|---|---|---|---|---|
|coupling_sweep|classical_fuzzy|high|44.5000|0.1707|0.0958|0.5520|0.7820|2.0133|0.1176|
|coupling_sweep|classical_fuzzy|low|44.5000|0.1693|0.0858|0.5369|0.7787|2.0333|0.1133|
|coupling_sweep|classical_fuzzy|medium|44.5000|0.1456|0.0953|0.5462|0.7851|1.9718|0.1273|
|coupling_sweep|classical_fuzzy|zero|44.5000|0.1738|0.0916|0.5669|0.7784|1.9972|0.1251|
|coupling_sweep|quantum_fuzzy|high|44.5000|0.5500|0.0176|0.6524|0.8709|2.6213|0.1687|
|coupling_sweep|quantum_fuzzy|low|44.5000|0.3829|0.0589|0.6442|0.8451|2.2994|0.1673|
|coupling_sweep|quantum_fuzzy|medium|44.5000|0.5024|0.0378|0.6673|0.8584|2.5039|0.1776|
|coupling_sweep|quantum_fuzzy|zero|44.5000|0.1911|0.0989|0.6320|0.8236|1.9342|0.1578|
|coupling_sweep|quantum_fuzzy_classifier|high|44.5000|0.5249|0.0193|0.6376|0.8618|2.5934|0.1671|
|coupling_sweep|quantum_fuzzy_classifier|low|44.5000|0.3487|0.0631|0.6162|0.8373|2.2730|0.1467|
|coupling_sweep|quantum_fuzzy_classifier|medium|44.5000|0.5222|0.0322|0.6738|0.8629|2.5338|0.1822|
|coupling_sweep|quantum_fuzzy_classifier|zero|44.5000|0.2427|0.0807|0.5831|0.8089|2.1107|0.1353|

## Tabela 4 — Transição de Regime Emocional
|scenario|strategy|transition_direction|episode_id|transition_point|transition_smoothness|ambiguous_zone_width|regime_dwell_time|stability_before_transition|stability_after_transition|hysteresis_index|
|---|---|---|---|---|---|---|---|---|---|---|
|emotional_transition|classical_fuzzy|forward|49.5000|17.1800|0.9606|0.6204|5.1500|0.3151|0.1935|-16.8000|
|emotional_transition|classical_fuzzy|reverse|49.5000|0.3800|0.9610|0.6400|5.1700|0.1700|0.2381|-16.8000|
|emotional_transition|quantum_fuzzy|forward|49.5000|41.7000|0.9530|0.2010|7.9500|0.5647|0.2702|-34.8000|
|emotional_transition|quantum_fuzzy|reverse|49.5000|6.9000|0.9486|0.2872|6.7700|0.2073|0.4572|-34.8000|
|emotional_transition|quantum_fuzzy_classifier|forward|49.5000|41.2500|0.9559|0.1802|7.5300|0.5624|0.2757|-37.6100|
|emotional_transition|quantum_fuzzy_classifier|reverse|49.5000|3.6400|0.9496|0.2888|7.1900|0.1911|0.4729|-37.6100|

## Tabela 5 — Robustez Relacional
|scenario|strategy|episode_id|resilience_score|robustness_of_bond|recovery_time|shock_effect_duration|return_to_cooperative_probability|post_shock_payoff|cooperation_drop|cooperation_rate|mutual_cooperation_rate|mean_average_payoff|conflict_persistence|strategy_switching_rate|synchronization_rate|alignment_persistence|relational_stability_index|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|relational_shocks|classical_fuzzy|49.5000|0.0466|0.6787|7.9596|5.8900|0.1097|1.8432|0.1077|0.3439|0.1282|1.9035|0.4404|0.4268|0.5686|0.1264|0.4136|
|relational_shocks|quantum_fuzzy|49.5000|0.2256|0.9339|2.7576|1.9100|0.4992|2.5321|0.1036|0.6925|0.5154|2.5621|0.1304|0.3258|0.6458|0.1682|0.6506|
|relational_shocks|quantum_fuzzy_classifier|49.5000|0.2077|0.8824|2.5455|2.2300|0.4505|2.4249|0.0906|0.6390|0.4636|2.4534|0.1856|0.3358|0.6492|0.1534|0.6203|

## Tabela 6 — Separabilidade Temporal
|scenario|strategy|silhouette_score|clustering_quality|inter_regime_distance|intraregime_compactness|temporal_separability_score|cluster_stability|distinguishability|
|---|---|---|---|---|---|---|---|---|
|temporal_separability|classical_fuzzy|0.2960|0.2960|3.3230|1.5058|0.6533|0.4843|2.2068|
|temporal_separability|quantum_fuzzy|0.2707|0.2707|3.3498|1.4822|0.6118|0.4626|2.2600|
|temporal_separability|quantum_fuzzy_classifier|0.2690|0.2690|3.4019|1.4753|0.6202|0.4677|2.3058|

## Hipóteses
- `H1`: supported (effect=0.3589) — Higher mutual cooperation under stronger coupling in Quantum-Fuzzy.
- `H2`: supported (effect=0.2737) — Lower collapse after betrayal indicates better rupture/recovery modeling.
- `H3`: mixed_or_not_supported (effect=-0.0076) — Smoother regime shifts under gradual emotional drift.
- `H4`: mixed_or_not_supported (effect=-0.0415) — Better temporal state-space organization in clustering metrics.
- `H5`: supported (effect=0.1444) — Dynamic-relational advantages exceed pointwise predictive gains.

## Figuras
- `data/results/qf_bench_v2_seed42_20260329_160212/dynamic_suite/betrayal_recovery/recovery_trajectories.png`
- `data/results/qf_bench_v2_seed42_20260329_160212/dynamic_suite/coupling_sweep/coupling_trends.png`
- `data/results/qf_bench_v2_seed42_20260329_160212/dynamic_suite/emotional_transition/transition_curves.png`
- `data/results/qf_bench_v2_seed42_20260329_160212/dynamic_suite/emotional_transition/transition_heatmap.png`
- `data/results/qf_bench_v2_seed42_20260329_160212/dynamic_suite/relational_shocks/shock_recovery.png`
- `data/results/qf_bench_v2_seed42_20260329_160212/dynamic_suite/temporal_separability/cluster_projection.png`

## Interpretação
As evidências favorecem principalmente H1, H2, H5. As hipóteses restantes ficaram mistas ou inconclusivas em H3, H4, o que mantém o reposicionamento do trabalho como benchmark comparativo orientado a expressividade dinâmica, não a dominância universal.
