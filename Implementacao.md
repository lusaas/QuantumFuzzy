EPIC — Quantum-Fuzzy Benchmark for Emotion-Aware Decision Prediction
ID

QF-BENCH-001

Título

Implementar benchmark comparativo entre modelos Classical Fuzzy e Quantum-Fuzzy para predição de decisão no Iterated Prisoner’s Dilemma

Tipo

Épico de pesquisa/implementação

Prioridade

Alta

Objetivo

Construir um pipeline reproduzível para:

representar estados emocionais por lógica fuzzy;
codificar esses estados em representações quânticas;
simular decisões no Iterated Prisoner’s Dilemma (IPD);
gerar dataset a partir das simulações;
comparar três abordagens:
Classical Fuzzy
Quantum-Fuzzy Encoding
Quantum-Fuzzy + classifier
avaliar impacto em:
capacidade preditiva,
separabilidade dos padrões,
sensibilidade a perturbações emocionais,
robustez comportamental,
custo computacional.
1. Contexto

Modelos clássicos têm limitação para representar ambiguidades emocionais graduais em cenários de decisão interdependente. A proposta deste épico é construir um benchmark técnico e reproduzível para verificar se uma codificação quantum-fuzzy melhora a representação e a predição de decisões sociais em relação a um baseline fuzzy clássico. O ambiente de decisão será o Iterated Prisoner’s Dilemma, justamente por ser controlado, mensurável e defensável metodologicamente.

2. Problema

Precisamos responder:

A codificação quantum-fuzzy de variáveis emocionais contínuas melhora a modelagem e a predição de decisões em cenários sociais iterados quando comparada a uma abordagem fuzzy clássica?

3. Hipótese
Hipótese principal

A representação quantum-fuzzy dos estados emocionais produz melhor expressividade e melhor desempenho preditivo do que a abordagem classical fuzzy no IPD.

Hipóteses secundárias
H1: a codificação quantum-fuzzy melhora a separação entre padrões de cooperação e defecção;
H2: o modelo quantum-fuzzy é mais sensível a pequenas perturbações emocionais;
H3: o dataset gerado por simulação quantum-fuzzy permite treinar classificadores com desempenho superior ao baseline clássico;
H4: o ganho de expressividade compensa parcialmente o custo computacional adicional.
4. Escopo
Incluído
modelagem fuzzy de variáveis emocionais;
implementação de baseline clássico fuzzy;
implementação de encoding quantum-fuzzy em Qiskit;
simulação do Iterated Prisoner’s Dilemma;
geração de dataset sintético;
treinamento de classificador sobre dataset gerado;
comparação quantitativa entre abordagens;
análise estatística e visualização dos resultados;
reprodutibilidade experimental.
Não incluído
validação psicológica real com humanos;
uso de hardware quântico real como requisito obrigatório;
múltiplos agentes além de 2 jogadores;
modelagem parent-child explícita;
quantum machine learning muito complexo na primeira versão;
experimentos com redes quânticas ou comunicação quântica.
5. Entregáveis
Entregável 1

Módulo de modelagem fuzzy

variáveis emocionais definidas;
funções de pertinência implementadas;
mecanismo de inferência fuzzy operacional.
Entregável 2

Módulo de simulação IPD clássico

dinâmica iterada implementada;
política de decisão baseada nos estados fuzzy;
logs por rodada.
Entregável 3

Módulo de encoding quantum-fuzzy

mapeamento 
𝜇
→
∣
𝜓
(
𝜇
)
⟩
μ→∣ψ(μ)⟩;
circuitos em Qiskit;
mecanismo de medição e recuperação de features.
Entregável 4

Gerador de dataset

exportação para CSV/Parquet;
versionamento de seeds e parâmetros;
metadados por experimento.
Entregável 5

Pipeline de benchmark

treinamento e avaliação de classificadores;
métricas agregadas;
tabelas comparativas;
gráficos.
Entregável 6

Pacote de reprodutibilidade

README;
requirements;
scripts de execução;
config centralizada;
notebook ou script final de benchmark.
6. Arquitetura proposta
6.1 Visão geral

O sistema terá 5 camadas:

Camada A — Configuração experimental

Responsável por:

seeds
número de rodadas
payoffs do IPD
perfis emocionais iniciais
parâmetros fuzzy
backend quântico/simulador
hiperparâmetros do classificador
Camada B — Representação emocional

Responsável por:

variáveis emocionais
normalização
pertinência fuzzy
vetores de estado emocionais
Camada C — Motor de decisão

Responsável por:

baseline classical fuzzy
quantum-fuzzy encoding
cálculo da ação do agente
atualização do estado por rodada
Camada D — Dataset builder

Responsável por:

registrar inputs e outputs
consolidar cada episódio
extrair features
salvar dataset tabular
Camada E — Benchmark e avaliação

Responsável por:

split treino/teste
treinamento de classificador
cálculo de métricas
comparação entre cenários
geração de figuras e tabelas
7. Modelo conceitual
7.1 Agentes

Dois agentes:

Agent A
Agent B
7.2 Variáveis emocionais

Usar inicialmente 4 variáveis:

trust
stress
empathy
frustration

Cada uma normalizada em 
[
0
,
1
]
[0,1].

7.3 Conjuntos fuzzy

Para cada variável:

low
medium
high
7.4 Ações possíveis
C = cooperate
D = defect
7.5 Saídas por rodada
ação do agente A
ação do agente B
payoff A
payoff B
estado emocional atualizado
probabilidade de cooperação
features intermediárias
8. Regras do baseline fuzzy
Exemplo de regras
R1: IF trust is high AND empathy is high THEN cooperation is high
R2: IF stress is high AND frustration is high THEN defection is high
R3: IF trust is low AND frustration is high THEN defection is high
R4: IF empathy is medium AND stress is low THEN cooperation is medium
R5: IF trust is medium AND frustration is medium THEN cooperation is medium
R6: IF stress is high AND empathy is low THEN defection is high
Estratégia de inferência
Mamdani ou Sugeno simples
defuzzificação por centroid ou weighted average
saída final: score contínuo de cooperação 
[
0
,
1
]
[0,1]
Regra de decisão
coopera se 
𝑠
𝑐
𝑜
𝑟
𝑒
≥
𝜏
score≥τ
defecciona se 
𝑠
𝑐
𝑜
𝑟
𝑒
<
𝜏
score<τ

Sugerido:

𝜏
=
0.5
τ=0.5 na versão inicial
depois testar sensibilidade de 
𝜏
τ
9. Modelo quantum-fuzzy
9.1 Codificação

Cada grau de pertinência 
𝜇
μ será codificado como:

∣
𝜓
(
𝜇
)
⟩
=
1
−
𝜇
∣
0
⟩
+
𝜇
∣
1
⟩
∣ψ(μ)⟩=
1−μ
	​

∣0⟩+
μ
	​

∣1⟩
9.2 Estratégia de encoding

Para cada variável emocional:

calcular pertinência fuzzy dominante ou vetor reduzido;
mapear para um qubit por variável, ou
compactar em menos qubits usando encoding angular.
Versão v1 recomendada

1 qubit por variável emocional

4 qubits emocionais por agente é demais para MVP;
então começar com:
2 qubits por agente usando agregação de variáveis, ou
4 qubits totais para o sistema, não por agente.
Sugestão prática para MVP

Criar duas features agregadas por agente:

cooperation tendency
conflict tendency

Cada uma codificada em 1 qubit.

Assim:

2 qubits para Agent A
2 qubits para Agent B
total = 4 qubits
9.3 Operações quânticas

Aplicar:

rotações 
𝑅
𝑦
(
𝜃
)
R
y
	​

(θ) para encoding da pertinência;
portas controladas para modelar dependência entre agentes;
opcionalmente entanglement leve com CNOT/CZ;
medição final para extração das probabilidades.
9.4 Saída do modelo

Extrair:

probabilidades de estados medidos;
expectation values;
features derivadas dos circuitos;
score de cooperação estimado.
10. Dinâmica do Iterated Prisoner’s Dilemma
10.1 Matriz de payoff

Usar matriz padrão:

C,C -> R,R
C,D -> S,T
D,C -> T,S
D,D -> P,P

Com restrição:

𝑇
>
𝑅
>
𝑃
>
𝑆
T>R>P>S
Valores sugeridos
T = 5
R = 3
P = 1
S = 0
10.2 Número de rodadas
MVP: 20 rodadas por episódio
Benchmark final: 50 a 100 rodadas por episódio
10.3 Atualização emocional

Após cada rodada:

trust aumenta com cooperação mútua;
frustration aumenta quando há exploração;
empathy decai com conflito repetido;
stress aumenta em sequências de defecção.
Exemplo simples
𝑡
𝑟
𝑢
𝑠
𝑡
𝑡
+
1
=
𝑐
𝑙
𝑖
𝑝
(
𝑡
𝑟
𝑢
𝑠
𝑡
𝑡
+
𝛼
1
⋅
𝑐
𝑜
𝑜
𝑝
_
𝑚
𝑢
𝑡
𝑢
𝑎
−
𝛼
2
⋅
𝑡
𝑟
𝑎
𝑖
𝑐
𝑎
𝑜
)
trust
t+1
	​

=clip(trust
t
	​

+α
1
	​

⋅coop_mutua−α
2
	​

⋅traicao)
𝑓
𝑟
𝑢
𝑠
𝑡
𝑟
𝑎
𝑡
𝑖
𝑜
𝑛
𝑡
+
1
=
𝑐
𝑙
𝑖
𝑝
(
𝑓
𝑟
𝑢
𝑠
𝑡
𝑟
𝑎
𝑡
𝑖
𝑜
𝑛
𝑡
+
𝛽
1
⋅
𝑡
𝑟
𝑎
𝑖
𝑐
𝑎
𝑜
+
𝛽
2
⋅
𝑐
𝑜
𝑛
𝑓
𝑙
𝑖
𝑡
𝑜
)
frustration
t+1
	​

=clip(frustration
t
	​

+β
1
	​

⋅traicao+β
2
	​

⋅conflito)
𝑠
𝑡
𝑟
𝑒
𝑠
𝑠
𝑡
+
1
=
𝑐
𝑙
𝑖
𝑝
(
𝑠
𝑡
𝑟
𝑒
𝑠
𝑠
𝑡
+
𝛾
1
⋅
𝑐
𝑜
𝑛
𝑓
𝑙
𝑖
𝑡
𝑜
−
𝛾
2
⋅
𝑐
𝑜
𝑜
𝑝
_
𝑚
𝑢
𝑡
𝑢
𝑎
)
stress
t+1
	​

=clip(stress
t
	​

+γ
1
	​

⋅conflito−γ
2
	​

⋅coop_mutua)
𝑒
𝑚
𝑝
𝑎
𝑡
ℎ
𝑦
𝑡
+
1
=
𝑐
𝑙
𝑖
𝑝
(
𝑒
𝑚
𝑝
𝑎
𝑡
ℎ
𝑦
𝑡
+
𝛿
1
⋅
𝑟
𝑒
𝑐
𝑖
𝑝
𝑟
𝑜
𝑐
𝑖
𝑑
𝑎
𝑑
𝑒
−
𝛿
2
⋅
ℎ
𝑜
𝑠
𝑡
𝑖
𝑙
𝑖
𝑑
𝑎
𝑑
𝑒
)
empathy
t+1
	​

=clip(empathy
t
	​

+δ
1
	​

⋅reciprocidade−δ
2
	​

⋅hostilidade)
11. Estratégias comparadas
Estratégia A — Classical Fuzzy

Entrada emocional -> inferência fuzzy -> ação

Estratégia B — Quantum-Fuzzy Encoding

Entrada emocional -> fuzzificação -> encoding quântico -> extração de score -> ação

Estratégia C — Quantum-Fuzzy + classifier

Entrada emocional + features quânticas + histórico -> classificador -> predição da ação

Classificadores sugeridos

Começar com:

Logistic Regression
Random Forest
XGBoost ou Gradient Boosting

Não colocar QML pesado na primeira versão.

12. Dataset
12.1 Unidade de observação

Uma linha por rodada ou uma linha por episódio.

Recomendação

Gerar dois datasets:

round-level dataset
episode-level dataset
12.2 Features mínimas
round_id
episode_id
agent_id
trust
stress
empathy
frustration
fuzzy_coop_score
fuzzy_conflict_score
quantum_feature_1
quantum_feature_2
previous_action_self
previous_action_other
cumulative_payoff
mutual_cooperation_count
mutual_defection_count
12.3 Targets
current_action
next_action
cooperation_probability
final_episode_outcome
13. Métricas de avaliação
13.1 Preditivas
Accuracy
Precision
Recall
F1-score
ROC-AUC
13.2 Comportamentais
taxa média de cooperação
número médio de mudanças de estratégia
payoff acumulado médio
tempo até estabilização
frequência de conflito persistente
13.3 Robustez
sensibilidade a ruído nas emoções
estabilidade sob seeds diferentes
variação com pequenas perturbações em 
𝜇
μ
13.4 Custo computacional
tempo total de execução
tempo por episódio
uso de memória
custo relativo por abordagem
14. Experimentos mínimos
EXP-01 — Sanity check fuzzy

Validar se as regras fuzzy produzem comportamento coerente.

Aceite
alto trust + alta empathy deve elevar cooperação;
alto stress + alta frustration deve elevar defecção.
EXP-02 — Sanity check quântico

Validar se a codificação quântica preserva monotonicidade aproximada.

Aceite
aumento de 
𝜇
μ deve refletir aumento consistente na amplitude/probabilidade associada ao estado “ativo”.
EXP-03 — Benchmark básico

Comparar A vs B em 1000 episódios.

Aceite
pipeline roda sem erro;
métricas geradas;
tabelas exportadas.
EXP-04 — Benchmark com classificador

Treinar classificador usando dados do B.

Aceite
F1-score e AUC calculados;
comparação contra baseline A.
EXP-05 — Sensibilidade

Aplicar pequenas perturbações nas emoções.

Aceite
curvas de sensibilidade por método;
análise comparativa disponível.
15. Critérios de aceite do épico

O épico será considerado concluído quando:

houver implementação funcional das 3 abordagens;
o pipeline gerar datasets reproduzíveis com seed fixa;
o benchmark for executável por linha de comando;
pelo menos 3 métricas preditivas e 3 comportamentais forem reportadas;
houver ao menos 1 tabela comparativa e 3 gráficos;
a documentação permitir replicação por terceiro;
os resultados forem exportados para pasta versionada;
houver discussão objetiva das limitações.
16. Estrutura de diretórios sugerida
project/
├── config/
│   ├── base.yaml
│   ├── fuzzy.yaml
│   ├── quantum.yaml
│   └── benchmark.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── results/
├── src/
│   ├── fuzzy/
│   │   ├── membership.py
│   │   ├── rules.py
│   │   └── inference.py
│   ├── game/
│   │   ├── ipd.py
│   │   ├── payoff.py
│   │   └── state_update.py
│   ├── quantum/
│   │   ├── encoding.py
│   │   ├── circuits.py
│   │   └── measurement.py
│   ├── models/
│   │   ├── baseline.py
│   │   ├── classifier.py
│   │   └── evaluation.py
│   ├── pipeline/
│   │   ├── simulate.py
│   │   ├── build_dataset.py
│   │   └── run_benchmark.py
│   └── utils/
│       ├── io.py
│       ├── seed.py
│       └── plots.py
├── notebooks/
├── tests/
├── README.md
└── requirements.txt
17. Subtickets
TICKET 1 — Definir modelo emocional

ID: QF-BENCH-002
Objetivo: especificar variáveis emocionais, domínio e regras de atualização.

Tasks
definir trust, stress, empathy, frustration;
definir domínio 
[
0
,
1
]
[0,1];
definir fórmulas de atualização;
documentar rationale.
Aceite
variáveis documentadas;
atualização implementada e testada.
TICKET 2 — Implementar membership functions

ID: QF-BENCH-003**

Tasks
criar low/medium/high para cada variável;
permitir triangular/trapezoidal;
incluir plot de validação.
Aceite
funções retornam pertinência válida em 
[
0
,
1
]
[0,1];
soma/coerência visual inspecionável.
TICKET 3 — Implementar motor de inferência fuzzy

ID: QF-BENCH-004**

Tasks
implementar regras;
agregar score de cooperação;
implementar defuzzificação.
Aceite
baseline fuzzy gera score contínuo;
cenários de teste passam.
TICKET 4 — Implementar ambiente IPD

ID: QF-BENCH-005**

Tasks
matriz de payoff;
loop iterado;
logging de rodadas;
integração com decisão fuzzy.
Aceite
episódios executam corretamente;
payoff acumulado consistente.
TICKET 5 — Implementar encoding quantum-fuzzy

ID: QF-BENCH-006**

Tasks
mapear 
𝜇
μ para rotações;
construir circuito em Qiskit;
extrair probabilidades/expectation values.
Aceite
circuito executa no simulador;
features quânticas exportáveis.
TICKET 6 — Integrar dependência entre agentes

ID: QF-BENCH-007**

Tasks
incluir CNOT/CZ opcional;
parametrizar força de acoplamento;
comparar com versão sem acoplamento.
Aceite
parâmetro de dependência funcional;
comportamento observável nos outputs.
TICKET 7 — Gerar dataset sintético

ID: QF-BENCH-008**

Tasks
salvar por rodada e por episódio;
versionar seed, config e timestamp;
exportar CSV/Parquet.
Aceite
dataset completo e reproduzível.
TICKET 8 — Treinar classificador

ID: QF-BENCH-009**

Tasks
preparar features;
split treino/validação/teste;
treinar 2 ou 3 classificadores;
registrar métricas.
Aceite
modelo treinado;
relatório comparativo salvo.
TICKET 9 — Benchmark e visualização

ID: QF-BENCH-010**

Tasks
comparar A, B, C;
gerar tabela de métricas;
gerar boxplots, curvas ROC, sensibilidade.
Aceite
benchmark final automatizado;
figuras prontas para paper.
TICKET 10 — Reprodutibilidade

ID: QF-BENCH-011**

Tasks
travar dependências;
gerar README;
script único de execução;
descrever seeds e configs.
Aceite
outro pesquisador consegue rodar do zero.
18. Fluxo de execução esperado
Etapa 1

Gerar perfis emocionais iniciais aleatórios ou controlados.

Etapa 2

Transformar perfis em scores fuzzy.

Etapa 3

Executar decisão pelo baseline clássico e pelo quantum-fuzzy.

Etapa 4

Rodar episódio do IPD por 
𝑁
N rodadas.

Etapa 5

Atualizar estados emocionais a cada rodada.

Etapa 6

Registrar features e targets.

Etapa 7

Treinar classificador com dataset gerado.

Etapa 8

Comparar desempenho e custo.

19. Riscos
Risco 1

Circuito quântico ficar grande demais

mitigação: começar com encoding reduzido e 4 qubits totais.
Risco 2

Regras fuzzy muito arbitrárias

mitigação: usar conjunto pequeno, transparente e justificável.
Risco 3

Sem ganho real sobre baseline

mitigação: posicionar o paper como benchmark comparativo, não como prova de superioridade universal.
Risco 4

Dataset sintético gerar overfitting

mitigação: variar seeds, perfis e parâmetros; usar validação cruzada.
Risco 5

Complexidade excessiva

mitigação: tratar classificador como camada opcional na v1.
20. Roadmap de implementação
Sprint 1
modelo emocional
membership functions
baseline fuzzy
ambiente IPD
Sprint 2
encoding quantum-fuzzy
circuitos em Qiskit
integração com IPD
Sprint 3
geração de dataset
classificador
benchmark inicial
Sprint 4
sensibilidade
visualizações
documentação final
21. Definição de pronto

Um incremento será considerado pronto quando:

código versionado;
testes mínimos passam;
config externa disponível;
resultados exportados;
documentação atualizada;
execução reproduzível com seed fixa.
22. Resultado esperado para o paper

Ao final da implementação, o projeto deve sustentar um paper com:

problema claro;
metodologia reproduzível;
baseline justo;
comparação experimental;
limitações explícitas.

A narrativa ideal do artigo fica:

Propomos um benchmark comparativo para avaliar se codificações quantum-fuzzy são úteis na representação e predição de decisões sob ambiguidade emocional em dilemas sociais iterados.

23. Versão curta do ticket, para Jira/GitHub
Summary

Implementar benchmark entre Classical Fuzzy, Quantum-Fuzzy Encoding e Quantum-Fuzzy + classifier para predição de decisões no Iterated Prisoner’s Dilemma.

Description

Desenvolver pipeline reproduzível que modele emoções por fuzzy logic, codifique essas informações em circuitos quânticos, simule episódios iterados do IPD, gere dataset sintético e compare desempenho preditivo, dinâmicas comportamentais e custo computacional entre abordagens.

Acceptance Criteria
baseline fuzzy implementado;
quantum encoding implementado em Qiskit;
dataset sintético gerado;
benchmark com métricas preditivas e comportamentais;
documentação de reprodutibilidade.
Dependencies
Python
NumPy/Pandas
scikit-learn
Qiskit
matplotlib
PyYAML