# sft-dataset-creator

`sft-dataset-creator` planeja, gera, valida e exporta datasets sintéticos de
SFT com rastreabilidade por documento e tarefa. O fluxo CutIA parte do pool
selecionado, rotula as tarefas aplicáveis com o Muse e gera os pares atribuídos
com a receita `assigned-v1`. O
[guia de geração do CutIA](docs/geracao-cutia.txt) reúne preparação, execução,
checkpoints e retomada.

O modo matricial v3 continua disponível como baseline:

```text
documentos selecionados × tasks habilitadas
```

Cada par recebe exatamente um slot inicial e uma requisição independente.
Retentativas permanecem no mesmo documento e na mesma task. Uma task sem
suporte suficiente pode encerrar seu slot como `skipped`; erros técnicos,
schema inválido e rejeições de qualidade usam até `--max-attempts`.

O fluxo atual inclui:

- 25 tasks built-in habilitadas por padrão;
- exatamente as roles `system`, `user` e `assistant` nos candidatos aceitos;
- validação Pydantic estrita depois da resposta do backend;
- documento completo no prompt, limitado apenas pelo orçamento real de tokens;
- Gemma 4 31B QAT local em quatro GPUs, com janela de 262.144 tokens;
- OpenAI Responses API oficial, online ou Batch, com orçamento e retomada;
- aprovação automática por regras de formato e qualidade, com checkpoints e
  retomada idempotente;
- exports `messages`, `prompt_completion` e `alpaca` somente de candidatos
  aceitos.

Nas novas execuções, a verificação de suporte factual fica reservada para uma
futura etapa de LLM-as-a-Judge. Tarefas que usam passagem, premissa ou contexto
continuam incluindo esse texto na mensagem do usuário.

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[dev,hf]'
```

Para inferência local:

```bash
python -m pip install -e '.[dev,hf,local]'
```

Para backend HTTP compatível com OpenAI:

```bash
python -m pip install -e '.[dev,hf,openai]'
```

O extra `openai` instala o SDK oficial e `tiktoken`. A credencial é lida
somente de `OPENAI_API_KEY`; ela não entra na configuração, banco ou logs.

## Pares atribuídos (receita `assigned-v1`)

Para uma base já selecionada, rotulada e materializada por um processo externo,
cuja linha traz `id`, `text` e a lista de tarefas atribuídas
(`sft_applicable_tasks`), use `planning_mode=assigned_pairs`. A run gera um
candidato por par recebido, sem seleção nem expansão para todas as tarefas.
Ela usa o catálogo revisado de 25 tarefas, sem `evidence` no schema e na
saída, com revisão apenas de formato:

```bash
.venv/bin/sft-dataset check-input -c smoke/cutia-assigned-v1.example.json
.venv/bin/sft-dataset plan -c smoke/cutia-assigned-v1.example.json --run-dir runs/cutia-assigned-v1
.venv/bin/sft-dataset run --plan runs/cutia-assigned-v1/plan.json
.venv/bin/sft-dataset export-prompts --recipe assigned-v1 --output docs/prompts-assigned-v1.json
```

Para o pool rotulado, o comando abaixo prepara a configuração a partir da
publicação concluída, com o SHA fixado, sem iniciar geração:

```bash
.venv/bin/python tools/prepare_cutia_generation.py \
  --labeler-work-dir runs/cutia-sft-base-pool-v1-labels-v2 \
  --template smoke/cutia-assigned-v1.example.json \
  --output runs/cutia-generation-v1/config.json
```

O template conserva o gerador e o limite de orçamento configurados. O helper
recusa exportações incompletas e não sobrescreve uma configuração existente.
O fluxo completo está em [docs/geracao-cutia.txt](docs/geracao-cutia.txt).

Contrato de entrada, catálogo, variantes, formatos, retentativas e contadores
estão em [docs/assigned-pairs.md](docs/assigned-pairs.md). O restante deste
README descreve o modo matricial (`document_task_matrix`), mantido como
baseline.

## As 25 tasks

Na ordem canônica:

1. `definition`
2. `closed_qa`
3. `summarization`
4. `information_extraction`
5. `comparison`
6. `classification`
7. `timeline`
8. `rewrite`
9. `concept_explanation`
10. `structured_extraction`
11. `fact_checking`
12. `taxonomy`
13. `short_answer`
14. `didactic_explanation`
15. `reasoning`
16. `multiple_choice_exact`
17. `binary_qa_exact`
18. `textual_entailment`
19. `semantic_similarity`
20. `extractive_qa`
21. `causal_multiple_choice`
22. `brazilian_cultural_choice`
23. `fact_verification_exact`
24. `sentiment_exact`
25. `intent_classification`

`reasoning` é a única task que permite um bloco `<think>...</think>`, seguido
da resposta final. As outras 24 rejeitam essas tags. Tasks de resposta exata
aceitam somente o label contratado, sem prefixo, pontuação ou explicação.

## Execução direta

É obrigatório escolher exatamente um mecanismo de volume:

- `--documents N`; ou
- `--selection-fraction F`.

Não existe `--examples` no planejamento matricial. O total inicial é derivado:

```text
planned_pairs = selected_documents × tasks_per_document
max_requests = planned_pairs × max_attempts
```

Smoke rápido com backend fake e todas as tasks:

```bash
.venv/bin/sft-dataset run \
  --dataset data/corpus.jsonl \
  --source local \
  --source-format jsonl \
  --documents 2 \
  --language pt-BR \
  --generator-plugin fake \
  --model fake-generator \
  --run-dir runs/local-matrix-fake
```

Para filtrar tasks, repita nomes sem pesos:

```bash
--task closed_qa --task extractive_qa --task reasoning
```

O filtro é normalizado para a ordem canônica. Valores `NAME=WEIGHT`, nomes
duplicados e nomes desconhecidos são rejeitados.

## Preflight

O preflight conta o corpus e calcula o volume derivado sem chamar modelo:

```bash
.venv/bin/sft-dataset preflight \
  --dataset data/corpus.jsonl \
  --source local \
  --source-format jsonl \
  --documents 10 \
  --max-attempts 3 \
  --shell
```

A saída contém:

```text
TOTAL_ROWS
ELIGIBLE_DOCS
SELECTED_DOCS
TASK_COUNT
TASKS_PER_DOCUMENT
PLANNED_PAIRS
INITIAL_REQUESTS
MAX_REQUESTS
```

Os mesmos filtros `--task NAME` aceitos por `run` também são aceitos pelo
preflight.

## Gemma 4 em quatro GPUs

O modelo local padrão é:

```text
google/gemma-4-31B-it-qat-w4a16-ct
```

Para esse checkpoint, a CLI mantém:

```text
context_window=262144
max_input_tokens=258048
max_output_tokens=4096
tensor_parallel_size=4
quantization=compressed-tensors
kv_cache_dtype=fp8
max_num_seqs=1
max_num_batched_tokens=16384
enable_chunked_prefill=true
enable_prefix_caching=true
```

O contexto não é reduzido silenciosamente. Se todas as seções couberem no
orçamento real, `source_excerpt` contém o documento completo e
`context_truncated=false`.

## OpenAI API em paralelo

`openai_api` usa exclusivamente a Responses API oficial em
`https://api.openai.com/v1`, mesmo se `OPENAI_BASE_URL` estiver definido.
Cada run fixa um único modelo e permanece isolada da run Gemma:

```bash
.venv/bin/sft-dataset run \
  --dataset data/corpus.jsonl \
  --source local --source-format jsonl \
  --documents 10 \
  --generator-plugin openai_api \
  --model gpt-5.6-terra \
  --api-mode batch \
  --budget-usd 100 \
  --budget-stop-usd 95 \
  --reasoning-effort low \
  --run-dir runs/openai-terra-batch-10docs
```

O modo `online` é apropriado para pilotos; `batch` tem desconto de 50% e pode
levar até 24 horas. `gpt-5.6-luna` é o default inicial sensível a custo, mas o
bake-off real Brasil × 25 de 24 de julho de 2026 qualificou somente
`gpt-5.6-terra` (96% na primeira tentativa), portanto Terra é o modelo escolhido
para a produção deste corpus. As opções específicas ficam em
`generation.params`, junto com um snapshot datado de preços. Antes de cada
despacho, a run reserva o custo máximo estimado e não ultrapassa o stop interno.
Usage real substitui a reserva após cada resultado.

Batch salva entrada, saída e erros em `api_batches/`. Na retomada, resultados
são casados por `custom_id=request_id`; batches já submetidos são encontrados
por metadata e slots terminais nunca são reenviados.

Para acompanhar Gemma e OpenAI lado a lado:

```bash
.venv/bin/sft-dataset dashboard \
  runs/gemma-producao runs/openai-terra-batch-10docs \
  --host 127.0.0.1 --port 8765
```

As configurações reproduzíveis do bake-off e do smoke Batch ficam em `smoke/`.
O seletor aplica 25/25 pares terminais, nenhum esgotado, mínimo de 92% na
primeira tentativa e menor custo por aceito:

```bash
.venv/bin/sft-dataset openai-bakeoff \
  runs/openai-bakeoff-gpt-5.4-mini-brasil-25-<id> \
  runs/openai-bakeoff-gpt-5.6-luna-brasil-25-<id> \
  runs/openai-bakeoff-gpt-5.6-terra-brasil-25-<id> \
  --budget-usd 5 \
  --output runs/openai-bakeoff-report.json
```

## Estados, retentativas e retomada

- `accepted`: candidato validado e exportável;
- `skipped`: task inaplicável por `insufficient_source_support`, terminal e sem
  candidato SFT;
- `pending`: ainda pode ser tentado;
- `exhausted`: esgotou `--max-attempts`, fazendo a run terminar `partial`.

Uma run termina `completed` quando todos os pares estão `accepted` ou
`skipped`. Retomar não chama novamente slots terminais:

```bash
.venv/bin/sft-dataset run --resume runs/minha-run
.venv/bin/sft-dataset status runs/minha-run
.venv/bin/sft-dataset inspect runs/minha-run --limit 10
```

## Planejar e executar separadamente

```bash
.venv/bin/sft-dataset validate --config config.json
.venv/bin/sft-dataset plan --config config.json --run-dir runs/minha-run
.venv/bin/sft-dataset run --plan runs/minha-run/plan.json
```

O plano v3 registra `planning_mode=document_task_matrix`, `require_evidence`,
tasks habilitadas, pares planejados, chamadas iniciais e máximo físico de chamadas.

## Artefatos

```text
runs/<run-id>/
  config.resolved.json
  manifest.json
  plan.json
  corpus-index.jsonl
  corpus-selected/
  run.db
  progress.json
  report.json
  api_batches/
  checkpoints/
  exports/
    generation_info.json
    messages/train.jsonl
    prompt_completion/train.jsonl
    alpaca/train.jsonl
```

`report.json` inclui pares planejados, aceitos, pulados, esgotados, chamadas
realizadas, skips, tokens, cache, custos por task e batches remotos.
`generation_info.json` registra as tasks habilitadas, totais planejado, aceito
e pulado, snapshot de preços e custo reconciliado.

## Compatibilidade

Planos/configs v1 e v2 continuam carregando com sua semântica e hashes
históricos. Retomadas antigas preservam distribuição ponderada, chunks,
reservas e limites legados; esses mecanismos não são usados por novas
execuções v3. Planos salvos antes da introdução de `require_evidence` preservam
o contrato de evidências para retomar requisições e respostas compatíveis. Os
números em `formalizacao-pipeline.md` e no artigo LaTeX são
resultados históricos do fluxo legado.

O modo `assigned_pairs` usa o plano v4 e a receita `assigned-v1`. Planos v3 e
anteriores continuam com a receita legada e o avaliador determinístico. Os IDs
históricos `short_answer` e `structured_extraction` são lidos como variantes de
`closed_qa` e `information_extraction` na receita nova.
`sft-dataset export-prompts --recipe legacy-v3` reproduz
`docs/prompts-25-tarefas.json`.

## Desenvolvimento

```bash
.venv/bin/pytest -q
```

Testes automatizados usam o backend fake. O smoke de GPU precisa executar a run
com `vllm_local`; apenas criar o plano ou usar o fake não valida o modelo real.

Mais detalhes estão em [docs/running.md](docs/running.md) e
[docs/architecture.md](docs/architecture.md).
