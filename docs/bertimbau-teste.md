# Teste rápido: BERTimbau como rotulador de tarefas

Executado em 03/12/2026, 16:11–16:18, minutos antes do desligamento da
máquina. **Resultado:** um BERTimbau-base treinado só com os rótulos do Muse no
piloto (9.733 documentos, 6 minutos numa GPU) passa a mesma meta usada para os
LLMs e empata com o Muse no gabarito do GPT. Ele roda a ~320 docs/s numa GPU,
contra 1,89 docs/s do Muse nas quatro. É um teste único e pequeno: ver as
ressalvas.

Arquivos: [script](bertimbau-teste/bertimbau_probe.py),
[relatório JSON completo](bertimbau-teste/bertimbau_report.json) (por tarefa,
concordância com o Muse, limiares), [log](bertimbau-teste/run.log).

## Como foi feito

| Item | Valor |
|---|---|
| Modelo | `neuralmind/bert-base-portuguese-cased` (BERTimbau-base, 110M), revisão `94d69c95f98f7d5b2a8700c420230ae10def0baa` |
| Saída | 25 logits com sigmoide (uma por tarefa, taxonomia **v1**) |
| Professor | máscaras do Muse Glimmer 30B FP8 `named` no piloto (`pilot/predictions/candidate_muse-glimmer-30b-fp8_named.jsonl`), grupos `bench` + `warmup` |
| Exclusão | os 410 documentos do gabarito do GPT foram retirados do treino (por `input_id`) |
| Treino / validação | 9.733 / 512 documentos (sorteio, semente 20261203) |
| Entrada | o mesmo texto renderizado do piloto, cortado em **512 tokens** |
| Perda | BCE; posições `2` do Muse ignoradas |
| Hiperparâmetros | 3 épocas, lote 16, AdamW lr 5e-5, decaimento 0,01, aquecimento 6%, bf16 |
| Hardware | 1 RTX 4000 Ada (GPU 0); treino em 347 s (~84 docs/s) |
| Avaliação | `reference_metrics` de `auto_evaluation.py`, a mesma função dos LLMs, sobre o gabarito do GPT (`gpt-6.2-astra`): calibração 205, teste 205 |

Duas variantes de decisão:

- **limiar 0,5** em todas as tarefas: imita o Muse, sem usar o gabarito;
- **limiares calibrados**: por tarefa, o limiar (0,05 a 0,95) que maximiza o
  F1 contra o GPT no split de **calibração**, aplicado ao teste. É uma vantagem
  que os LLMs não tiveram.

O Muse foi recalculado pelo mesmo script para conferir a avaliação: deu
0,9563 / 0,9041 no teste, contra 0,9564 / 0,9090 oficiais. A diferença de recall
vem de 2 documentos que o piloto oficial resolve pelo revisor (status `long`) e
que o script contou como "nenhuma tarefa".

## Resultado no teste (205 documentos)

Meta do piloto: precisão macro conservadora ≥ 0,90 e recall ≥ 0,85, cobertura
≥ 0,95 (a cobertura do gabarito no teste é 1,000).

| Sistema | Precisão | Recall | 9 tarefas: P | 9 tarefas: R | Passa | Docs/s |
|---|---:|---:|---:|---:|:---:|---:|
| Muse 30B / named (oficial) | 0,9564 | 0,9090 | 0,879 | 0,793 | sim | 1,89 (4 GPUs) |
| **BERTimbau, limiar 0,5** | **0,9586** | **0,9052** | 0,885 | 0,777 | **sim** | **~320 (1 GPU)** |
| **BERTimbau, limiares calibrados** | 0,9492 | **0,9608** | 0,859 | **0,898** | **sim** | ~320 (1 GPU) |
| Qwen3-8B / named | 0,9540 | 0,7800 | — | — | não | 12,50 (4 GPUs) |
| Qwen3-4B / mask | 0,8858 | 0,9677 | — | — | não | 30,04 (4 GPUs) |

"9 tarefas" são as que distinguem documentos (`timeline`, `concept_explanation`,
`taxonomy`, `didactic_explanation`, `multiple_choice_exact`,
`causal_multiple_choice`, `brazilian_cultural_choice`, `sentiment_exact`,
`intent_classification`). Muse: valores oficiais (o recálculo deu 0,879 / 0,788).

Comparações sem aprendizado, no mesmo teste e com a mesma função (medidas às 16:30):

| Sistema | Precisão | Recall | 9 tarefas: P | 9 tarefas: R |
|---|---:|---:|---:|---:|
| Marcar todas as 25 tarefas | 0,8849 | 1,0000 | 0,680 | 1,000 |
| BERTimbau sem ajuste, semente 0 | 0,8488 | 0,5596 | 0,691 | 0,497 |
| BERTimbau sem ajuste, semente 1 | 0,8528 | 0,4551 | 0,702 | 0,555 |
| BERTimbau sem ajuste, semente 2 | 0,8478 | 0,4012 | 0,577 | 0,145 |

Sem ajuste, a camada de 25 saídas é aleatória: as probabilidades ficam entre
0,36 e 0,65 e o resultado muda com a semente. A precisão de ~0,85 é só a taxa
de positivos do gabarito. "Marcar tudo" quase passa na precisão (0,885), o que
mostra quanto o gabarito do GPT é permissivo.

### Zero-shot por similaridade entre documento e rubrica

Teste justo "sem exemplos" para encoders, rodado às 16:34
([script](bertimbau-teste/zeroshot_similarity.py),
[resultado](bertimbau-teste/zeroshot_report.json)). O Qwen3-Embedding-0.6B
(o mesmo do mapa de temas) codifica cada rubrica v1 como consulta com instrução
e cada documento do gabarito como texto (até 8.192 tokens). A nota de cada par
documento–tarefa é o cosseno. Nenhum rótulo entra nas notas; os limiares, um por
tarefa, foram escolhidos na metade de calibração (máximo F1), como no BERT
calibrado.

| Sistema (teste) | Precisão | Recall | 9 tarefas: P | 9 tarefas: R | Tarefas marcadas por doc |
|---|---:|---:|---:|---:|---:|
| Marcar todas | 0,8849 | 1,0000 | 0,680 | 1,000 | 25,0 |
| **Zero-shot por similaridade** | **0,9101** | **0,9597** | **0,750** | **0,907** | 23,4 |
| BERTimbau calibrado | 0,9492 | 0,9608 | 0,859 | 0,898 | — |
| BERTimbau, limiar 0,5 | 0,9586 | 0,9052 | 0,885 | 0,777 | — |
| Muse (oficial) | 0,9564 | 0,9090 | 0,879 | 0,793 | — |

AUC média no teste (0,5 = acaso, 1 = perfeito): **0,655**. Por tarefa:
`brazilian_cultural_choice` 0,86, `timeline` 0,82, `intent_classification`
0,67, `concept_explanation` 0,65, `multiple_choice_exact` 0,63,
`causal_multiple_choice` 0,61, `didactic_explanation` 0,59, `sentiment_exact`
0,55, `taxonomy` 0,51.

Leitura: a similaridade tem sinal fraco (AUC 0,66). Os limiares escolhidos
marcam 23,4 das 25 tarefas por documento, ou seja, quase "marcar tudo", e isso
basta para **passar na meta macro** (0,910 / 0,960). Nas 9 tarefas que
distinguem documentos ela fica muito atrás do BERT e do Muse em precisão
(0,75 contra ~0,88). **Consequência para o relatório:** a meta macro sobre 25
tarefas, com este gabarito permissivo, aprova até um classificador quase trivial;
a comparação que separa os sistemas é a das 9 tarefas.

Por tarefa (precisão/recall conservadores no teste):

| Tarefa | Positivos no gabarito | Muse | BERT 0,5 | BERT calibrado |
|---|---:|---:|---:|---:|
| `timeline` | 108 | 0,80/0,98 | 0,79/0,98 | 0,86/0,94 |
| `concept_explanation` | 190 | 0,99/0,85 | 0,98/0,85 | 0,96/0,99 |
| `taxonomy` | 180 | 0,95/0,88 | 0,95/0,92 | 0,92/0,98 |
| `didactic_explanation` | 194 | 0,99/0,87 | 0,99/0,89 | 0,98/0,99 |
| `multiple_choice_exact` | 180 | 0,95/0,82 | 0,96/0,82 | 0,92/0,94 |
| `causal_multiple_choice` | 161 | 0,98/0,75 | 0,98/0,75 | 0,94/0,91 |
| `brazilian_cultural_choice` | 38 | 0,74/0,92 | 0,76/0,89 | 0,78/0,84 |
| `sentiment_exact` | 128 | 0,98/0,35 | 1,00/0,23 | 0,83/0,80 |
| `intent_classification` | 76 | 0,51/0,67 | 0,57/0,66 | 0,55/0,68 |

Concordância com o Muse nos 512 documentos separados do treino: acurácia média
de 0,954 nas 25 tarefas. Nas difíceis: `intent_classification` 0,81,
`multiple_choice_exact` 0,87, `causal_multiple_choice` 0,88, `taxonomy` 0,90,
`timeline` 0,91, `sentiment_exact` 0,92.

## Leitura

- **Com limiar 0,5 o BERT vira uma cópia barata do Muse**: mesmos números,
  mesmas fraquezas (`sentiment_exact` ainda pior, 0,23 de recall;
  `intent_classification` igualmente fraco).
- **Os limiares calibrados sobem o recall** (0,96; `sentiment_exact` de 0,23
  para 0,80), porque o GPT é permissivo. A maioria dos limiares caiu para 0,05:
  o ajuste aproxima o BERT do critério do GPT, não necessariamente do que é
  certo. É a vantagem de ter probabilidades, que o Muse (dígito guloso) não dá.
- **Custo**: treino de 6 min numa GPU; inferência medida de 319,6 docs/s numa
  GPU (bf16, 512 tokens, lote 64). Com 4 réplicas, estimativa de ~1.280 docs/s:
  ~8 min para os 600 mil do pool e ~1h20 para os 5,9 milhões do corpus. O Muse
  leva ~3,7 dias e ~36 dias, respectivamente.

## Ressalvas (obrigatórias no relatório)

1. **Teste pequeno e único**: 205 documentos, uma semente, uma configuração.
   Diferenças de ±0,01 entre BERT e Muse são ruído.
2. **O BERT aprende o Muse**, não a verdade; a referência continua sendo
   automática (GPT), sem anotação humana.
3. **Taxonomia v1**. A rotulagem publicada é v2; para usar em produção é preciso
   treinar com os rótulos v2 dos 600 mil documentos e reavaliar (o gabarito do
   GPT só cobre as 21 tarefas comuns às duas versões).
4. **Corte em 512 tokens**: 65% dos documentos do pool passam disso (medido com
   o tokenizador do Qwen). O teste não separou o resultado por tamanho; tarefas
   que contam eventos no texto todo (`timeline`, `numerical_reasoning`) são as
   mais expostas.
5. **Limiares calibrados usam o split de calibração do próprio gabarito**; os
   LLMs não tiveram esse ajuste. A comparação justa com o Muse é a de limiar 0,5.
6. **O que cada sistema recebeu.** Os LLMs não foram ajustados, mas receberam
   as 25 rubricas no prompt (zero exemplos). O BERT recebeu 9.733 exemplos
   rotulados pelo Muse (~1,5 h de Muse nas 4 GPUs) e nenhuma rubrica. Sem ajuste
   ele não tem como ler instruções: a saída é aleatória, então a linha "sem
   ajuste" é a base do acaso, não um equivalente do zero-shot dos LLMs. Um
   zero-shot justo para encoders (similaridade entre documento e rubrica, ou
   modelo de inferência textual) não foi testado. O resultado mostra que as
   decisões do Muse podem ser transferidas a um modelo barato, não que o BERT
   entende as tarefas sozinho.
7. Os pesos treinados **não foram salvos** (teste descartável); o script refaz
   tudo em ~7 min.

## Próximos passos sugeridos

1. Treinar com os rótulos v2 do `train` (300 mil) e validar contra o Muse na
   `reserve`; avaliar as 21 tarefas comuns no gabarito do GPT, separando
   documentos até 512 tokens dos maiores.
2. Testar um encoder de contexto longo (mmBERT, EuroBERT) para os 65% que
   passam de 512 tokens.
3. Se confirmado, usar em cascata: o BERT decide os casos com probabilidade
   próxima de 0 ou 1 e manda a faixa duvidosa ao Muse.
