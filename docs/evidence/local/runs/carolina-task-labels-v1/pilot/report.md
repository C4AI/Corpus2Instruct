# Relatório do piloto

Entradas distintas no train: 5.908.023. Documentos longos no benchmark: 10. Tarefas raras: intent_classification.

Fila de contexto longo no corpus inteiro: 8.291 documentos, ≈218 milhões de tokens (3,43 caracteres/token); 30 excedem a janela do revisor e são avaliados pelo trecho inicial.

## Primeira passagem (10 mil linhas, quatro réplicas)

| Candidato | docs/s | revisão | longos | cache prefixo | preempções | saídas inválidas | dias (total) | GPU-h | concordância c/ Gemma (P/R macro) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qwen3-8b-fp8/named` | 12,5 | 0,4% | 0,06% | 46,9% | 1.683 | 0 | 5,68 | 546 | 0,743 / 0,808 |
| `qwen3-8b-fp8/ids` | 16,6 | 8,8% | 0,06% | 52,4% | 184 | 0 | 6,58 | 632 | 0,681 / 0,757 |
| `qwen3-8b-fp8/mask` | 19,9 | 0,4% | 0,06% | 57,1% | 171 | 0 | 3,66 | 351 | 0,652 / 0,933 |
| `qwen3-4b-fp8/named` | 17,9 | 99,8% | 0,06% | 58,3% | 25 | 0 | 30,81 | 2.957 | 0,864 / 0,521 |
| `qwen3-4b-fp8/ids` | 22,8 | 23,2% | 0,06% | 59,8% | 20 | 1 | 9,33 | 896 | 0,654 / 0,934 |
| `qwen3-4b-fp8/mask` | 30,0 | 1,7% | 0,06% | 60,3% | 2 | 0 | 2,84 | 273 | 0,646 / 0,980 |
| `muse-glimmer-30b-fp8/named` | 1,9 | 1,2% | 0,01% | 60,7% | 0 | 0 | 36,60 | 3.513 | 0,721 / 0,974 |

## Revisor (Gemma 4 31B QAT)

| Layout | grupo | docs | docs/s | tokens/s |
|---|---|---:|---:|---:|
| `gemma4-31b-qat/tp4` | review_bench | 1.000 | 1,45 | 3.019 |
| `gemma4-31b-qat/tp4` | long | 9 | 0,90 | 24.522 |
| `gemma4-31b-qat/tp4` | annotation | 396 | 1,37 | 3.474 |
| `gemma4-31b-qat/tp4` | enrichment_pool | 25 | 3,99 | 9.648 |
| `gemma4-31b-qat/tp2x2` | review_bench | 1.000 | 2,54 | 5.281 |

## Melhor configuração da varredura (por réplica)

| Modelo | max_num_seqs | max_num_batched_tokens | docs/s |
|---|---:|---:|---:|
| `qwen3-8b-fp8` | 64 | 8192 | 3,1 |
| `qwen3-4b-fp8` | 64 | 16384 | 4,4 |

A concordância com o Gemma é um indicador provisório. A escolha de produção depende da avaliação da amostra
humana adjudicada (`pilot --gold`).
