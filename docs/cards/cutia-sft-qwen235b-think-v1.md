---
language:
- pt
license: other
pretty_name: CutIA SFT — Qwen3-235B, perfil think (v1)
size_categories:
- 1M<n<10M
task_categories:
- text-generation
- question-answering
tags:
- sft
- synthetic
- portuguese
- instruction-tuning
configs:
- config_name: messages
  default: true
  data_files:
  - split: train
    path: data/messages/*.parquet
- config_name: prompt_completion
  data_files:
  - split: train
    path: data/prompt_completion/*.parquet
- config_name: alpaca
  data_files:
  - split: train
    path: data/alpaca/*.parquet
---

# CutIA SFT — Qwen3-235B, perfil think (v1)

Este conjunto tem **5.687.426 exemplos sintéticos de instrução em português brasileiro**. Ele é
destinado ao SFT dos modelos CutIA.

- **Origem dos exemplos:** foram gerados com o Corpus2Instruct, de Matheus Costa Monteiro (C4AI),
  a partir dos 300 mil documentos de
  [`br-llm-data/cutia-sft-base-pool-v1`](https://huggingface.co/datasets/br-llm-data/cutia-sft-base-pool-v1).
- **Como as tarefas foram escolhidas:** cada documento recebeu tarefas atribuídas por um rotulador
  (`task-labels-v2`). Cada par (documento, tarefa) virou um exemplo, pela receita `assigned-v1`
  com o catálogo `cutia-catalog-v2`, de 25 tarefas.

| | |
|---|---|
| Gerador | `Qwen/Qwen3-235B-A22B-Instruct-2507-FP8` (vLLM 0.29, local, 8× H100) |
| Aluno-alvo | `Qwen/Qwen3-4B-Instruct-2507` (template de chat e prompt de sistema fixos) |
| Estilo de resposta | `think`: raciocínio explícito em `<think>…</think>` nas tarefas de raciocínio |
| Prompt de sistema | `Responda em português brasileiro.` |
| Revisão | só de formato, determinística: sem juiz LLM e sem conferência na fonte |
| Pares planejados | 5.863.803 |
| Aceitos | 5.687.426 (97,0%) |
| Tokens processados | 13,6 bi de entrada (77% em cache de prefixo) e 3,4 bi de saída |
| Hash da configuração | `d04f8198424ecbea61d0738b71b3358f38ef7f2a7ded13895f92b62b1fa4ff4e` |

**Créditos:** o Corpus2Instruct é de autoria de **Matheus Costa Monteiro** (MONTEIRO, M. C.). Também
são dele a receita `assigned-v1`, o catálogo de 25 tarefas com os seus prompts e validadores e o
rotulador de tarefas (`dataset_task_labeler`). Se usar este conjunto, cite o Corpus2Instruct
(ver [Créditos e citação](#créditos-e-citação)).

## Formatos

São três formatos, com o mesmo conteúdo, os mesmos ids e a mesma ordem. Há só o split `train`.

| Config | Campos do exemplo |
|---|---|
| `messages` (padrão) | `messages`: lista de `{role, content}` (system, user, assistant) |
| `prompt_completion` | `prompt`, `completion` |
| `alpaca` | `instruction`, `input`, `output` |

Os três formatos também trazem estes metadados:

| Campo | Conteúdo |
|---|---|
| `id` | identificador do exemplo |
| `source` | fonte do documento: `wikipedia`, `wikipedia_rephrase_pt` ou `carolina` |
| `document_id` | documento do pool de origem |
| `task` | tarefa do catálogo |
| `variant` | variante da tarefa: formato da resposta, número de opções, rótulo-alvo etc. |
| `difficulty` | `easy`, `medium` ou `hard` |
| `source_task_ids` | tarefas que o rotulador atribuiu ao documento |
| `recipe` | receita de geração |
| `model` | modelo gerador |

```python
from datasets import load_dataset
ds = load_dataset("br-llm-data/cutia-sft-qwen235b-think-v1", "messages", split="train")
```

## Composição

Exemplos por fonte:

| Fonte | Exemplos |
|---|---|
| `wikipedia_rephrase_pt` | 2.274.317 |
| `wikipedia` | 2.131.597 |
| `carolina` | 1.281.512 |

Exemplos por dificuldade:

| Dificuldade | Exemplos |
|---|---|
| `medium` | 2.844.768 |
| `easy` | 1.421.477 |
| `hard` | 1.421.181 |

Há 378.805 exemplos com bloco `<think>`: todos os de `reasoning` e de `numerical_reasoning`. Nas
outras tarefas a resposta é direta.

Exemplos por tarefa:

| Tarefa | Planejados | Aceitos | Aceitos (%) |
|---|---:|---:|---:|
| `rewrite` | 299.970 | 295.691 | 98,6 |
| `extractive_qa` | 299.960 | 287.286 | 95,8 |
| `closed_qa` | 299.953 | 299.241 | 99,8 |
| `textual_entailment` | 299.952 | 295.216 | 98,4 |
| `binary_qa_exact` | 299.950 | 297.278 | 99,1 |
| `fact_verification_exact` | 299.947 | 288.447 | 96,2 |
| `fact_checking` | 299.927 | 299.475 | 99,8 |
| `information_extraction` | 299.896 | 285.990 | 95,4 |
| `definition` | 299.884 | 298.108 | 99,4 |
| `summarization` | 298.393 | 276.810 | 92,8 |
| `semantic_similarity` | 297.169 | 295.302 | 99,4 |
| `classification` | 289.497 | 289.321 | 99,9 |
| `reasoning` | 277.322 | 275.967 | 99,5 |
| `multiple_choice_exact` | 258.359 | 248.554 | 96,2 |
| `taxonomy` | 243.989 | 209.989 | 86,1 |
| `didactic_explanation` | 227.993 | 226.489 | 99,3 |
| `concept_explanation` | 223.169 | 222.291 | 99,6 |
| `comparison` | 186.202 | 181.236 | 97,3 |
| `causal_multiple_choice` | 172.818 | 170.826 | 98,8 |
| `timeline` | 164.812 | 160.649 | 97,5 |
| `intent_classification` | 157.074 | 156.263 | 99,5 |
| `numerical_reasoning` | 136.416 | 102.838 | 75,4 |
| `sentiment_exact` | 80.668 | 75.932 | 94,1 |
| `brazilian_cultural_choice` | 78.936 | 76.753 | 97,2 |
| `procedural_qa` | 71.547 | 71.474 | 99,9 |

## O que ficou de fora

Cada par teve até **3 tentativas**. Uma tentativa só é aceita se passar pelos validadores de formato
da tarefa. Alguns exemplos do que eles exigem:
- o número da conta está no enunciado;
- o resumo é mais curto que o trecho;
- a pergunta não cita um texto ausente;
- cada item da taxonomia aparece em exatamente uma categoria.

Ficaram de fora:
- **167.191 pares esgotados (2,9%):** as 3 tentativas foram reprovadas. A maior parte é de
  `taxonomy`, `numerical_reasoning` e `summarization`. Por isso essas tarefas têm aceitação menor.
- **9.186 pares pulados (0,2%):** o próprio gerador declarou que o documento não sustenta a tarefa
  (`insufficient_source_support`).

O `report.json` traz os déficits por tarefa e dificuldade, e o `generation_info.json` traz os
códigos de falha e os diagnósticos.

## Limitações conhecidas

- **A revisão é só de formato.** Ninguém conferiu a correção factual contra o documento. Num
  piloto, os documentos da Wikipedia com valores de predefinição apagados (por exemplo, "população
  estimada em habitantes") levaram os geradores a inventar números. Exemplos assim podem ter passado.
- **Viés de comprimento nas alternativas.** Nas tarefas de múltipla escolha, a alternativa correta é
  a mais longa em **62,2%** dos 496.133 itens. Ao acaso seria 20–25%. A letra correta está
  equilibrada entre as opções.
- **Distribuição herdada do pool.** O pool vem de Wikipedia, de reescritas da Wikipedia e do Corpus
  Carolina, e a mistura de domínios acompanha essas fontes.

## Licença

O conjunto é composto. O conteúdo derivado da Wikipedia e das suas reescritas segue a licença da
Wikipedia (CC BY-SA), que exige atribuição e compartilhamento pela mesma licença. O conteúdo
derivado do Corpus Carolina segue a licença de cada documento de origem, registrada no pool. Confira
a licença de cada componente antes de redistribuir. O acesso é liberado manualmente pelo grupo.

## Créditos e citação

- **Corpus2Instruct, receita, catálogo de tarefas, prompts, validadores e rotulador:** Matheus
  Costa Monteiro ([ORCID 0009-0009-4542-6236](https://orcid.org/0009-0009-4542-6236),
  [Lattes](https://lattes.cnpq.br/3420386831460864)), C4AI.
- **Geração:** feita na DGX H100 do grupo, com a camada de execução em Slurm e Docker do
  Corpus2Instruct.
- **Documentos de origem:** autores da Wikipedia em português e do Corpus Carolina. Cada fonte
  conserva os seus créditos e a sua licença.

```bibtex
@software{monteiro_corpus2instruct_2026,
  author  = {Monteiro, Matheus Costa},
  title   = {Corpus2Instruct: geração local de datasets para instruction tuning},
  version = {0.4.0},
  year    = {2026},
  url     = {https://github.com/C4AI/Corpus2Instruct}
}
```

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `data/<formato>/train-*.parquet` | exemplos, em 23 partes por formato |
| `generation_info.json` | contrato da receita, tokens, códigos de falha e diagnósticos por tarefa |
| `report.json` | relatório da run: tentativas por desfecho, pulados e déficits por tarefa e dificuldade |
