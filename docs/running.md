# Guia de execução

Novas execuções usam o plano matricial v3. O volume não é informado por
`--examples`: ele é derivado de documentos selecionados × tasks habilitadas.

## Pre-checks

```bash
source .venv/bin/activate
.venv/bin/corpus2instruct plugins
.venv/bin/corpus2instruct run --help
.venv/bin/pytest -q
```

Em máquinas NVIDIA:

```bash
nvidia-smi
```

## Seleção e volume

Escolha exatamente uma opção:

```bash
--documents 100
```

ou:

```bash
--selection-fraction 0.2
```

Todas as 25 tasks são habilitadas por padrão. Para usar um subconjunto:

```bash
--task closed_qa \
--task extractive_qa \
--task reasoning
```

`--task` é apenas filtro. Pesos (`closed_qa=1`), duplicatas e nomes
desconhecidos falham antes do planejamento. O filtro sempre volta à ordem
canônica.

O cálculo é automático:

```text
PLANNED_PAIRS = SELECTED_DOCS × TASKS_PER_DOCUMENT
INITIAL_REQUESTS = PLANNED_PAIRS
MAX_REQUESTS = PLANNED_PAIRS × MAX_ATTEMPTS
```

## Preflight

Fonte local:

```bash
.venv/bin/corpus2instruct preflight \
  --dataset data/corpus.jsonl \
  --source local \
  --source-format jsonl \
  --documents 10 \
  --max-attempts 3 \
  --progress-every 0 \
  --shell
```

Hugging Face:

```bash
.venv/bin/corpus2instruct preflight \
  --dataset costadev00/wikipedia-pt-br-extract \
  --dataset-revision <commit> \
  --source huggingface \
  --split train \
  --streaming \
  --profile wikipedia_ptbr \
  --id-field page_id \
  --text-field text \
  --title-field title \
  --sections-field section_texts \
  --license-field license \
  --selection-fraction 0.2 \
  --max-attempts 5 \
  --shell
```

A saída contém `TOTAL_ROWS`, `ELIGIBLE_DOCS`, `SELECTED_DOCS`, `TASK_COUNT`,
`TASKS_PER_DOCUMENT`, `PLANNED_PAIRS`, `INITIAL_REQUESTS` e `MAX_REQUESTS`.
Não é necessário transformar esses valores em outro argumento da run.

## Perfil A: CPU/CI com backend fake

```bash
.venv/bin/corpus2instruct run \
  --dataset data/corpus.jsonl \
  --source local \
  --source-format jsonl \
  --documents 2 \
  --language pt-BR \
  --generator-plugin fake \
  --model fake-generator \
  --max-attempts 3 \
  --run-dir runs/dev-matrix-fake
```

O fake cobre os 25 contratos e permite testar skips/retries, mas não mede
qualidade de linguagem.

## Perfil B: OpenAI Responses API oficial

```bash
python -m pip install -e '.[dev,hf,openai]'
export OPENAI_API_KEY=<chave>

.venv/bin/corpus2instruct run \
  --dataset runs/wiki-brazil-full-1000/corpus-selected.jsonl \
  --source local \
  --source-format jsonl \
  --documents 1 \
  --language pt-BR \
  --profile wikipedia_ptbr \
  --generator-plugin openai_api \
  --model gpt-5.6-luna \
  --api-mode online \
  --budget-usd 5 \
  --budget-stop-usd 4.50 \
  --reasoning-effort low \
  --max-attempts 3 \
  --run-dir runs/openai-luna-online-brasil
```

`openai_api` fixa o endpoint oficial e ignora `OPENAI_BASE_URL`. A chave nunca
é serializada. Para produção, troque para `--api-mode batch`,
`--budget-usd 100` e `--budget-stop-usd 95`. O Batch oferece desconto de 50%,
pode levar até 24 horas e mantém até dois batches ativos, cada um com no máximo
100 requests e 4,5 milhões de tokens enfileirados.

O backend usa Structured Outputs estrito, `store=false`,
`truncation=disabled`, `reasoning.effort=low`, `text.verbosity=low`, cache
implícito por documento e saída máxima de 4.096 tokens. Não há fallback para
JSON sem schema nem troca silenciosa de modelo.

`openai_compatible` continua disponível para endpoints de terceiros baseados
em Chat Completions, mas não é usado pelo fluxo oficial acima.

### Bake-off reproduzível

As três configurações em `smoke/openai-pilot-*.json` usam o mesmo registro
Brasil e stops cuja soma é US$ 4,70, abaixo do teto conjunto de US$ 5:

```bash
for MODEL in gpt-5.4-mini gpt-5.6-luna gpt-5.6-terra; do
  RUN="runs/openai-bakeoff-${MODEL}-brasil-25-<sufixo-novo>"
  .venv/bin/corpus2instruct plan \
    --config "smoke/openai-pilot-${MODEL}-brasil.json" \
    --run-dir "$RUN"
  .venv/bin/corpus2instruct run --plan "$RUN/plan.json"
done

.venv/bin/corpus2instruct openai-bakeoff \
  runs/openai-bakeoff-gpt-5.4-mini-brasil-25-<sufixo> \
  runs/openai-bakeoff-gpt-5.6-luna-brasil-25-<sufixo> \
  runs/openai-bakeoff-gpt-5.6-terra-brasil-25-<sufixo> \
  --budget-usd 5 \
  --output runs/openai-bakeoff-report.json
```

No bake-off de 24 de julho de 2026, mini terminou 24/25 e Luna 23/25. Terra
terminou 25/25, sem esgotamentos, com 24/25 aceitos na primeira tentativa e
custo online de US$ 2,3343. Pela regra objetiva, Terra venceu.

Produção sobre o mesmo snapshot congelado, mantendo Gemma em outro `run_dir`:

```bash
.venv/bin/corpus2instruct run \
  --dataset runs/wiki-brazil-full-1000/corpus-selected.jsonl \
  --source local \
  --source-format jsonl \
  --selection-fraction 1 \
  --generator-plugin openai_api \
  --model gpt-5.6-terra \
  --api-mode batch \
  --budget-usd 100 \
  --budget-stop-usd 95 \
  --reasoning-effort low \
  --max-attempts 3 \
  --run-dir runs/openai-terra-batch-wiki-brazil-producao
```

O stop é por run. Subtraia do `--budget-stop-usd` qualquer gasto de pilotos ou
diagnósticos que deva compartilhar o mesmo teto financeiro global.

### Smoke Batch do vencedor

```bash
RUN=runs/openai-smoke-batch-gpt-5.6-terra-brasil-25-<sufixo-novo>

.venv/bin/corpus2instruct plan \
  --config smoke/openai-smoke-gpt-5.6-terra-batch-brasil.json \
  --run-dir "$RUN"
.venv/bin/corpus2instruct run --plan "$RUN/plan.json"
.venv/bin/corpus2instruct run --resume "$RUN"
.venv/bin/python smoke/verify_openai_batch_run.py "$RUN"
```

O segundo `run --resume` comprova a idempotência: não cria batch nem chamada
adicional para slots terminais. Só considere o smoke aprovado quando o
verificador confirmar plano v3, Brasil × 25, contratos, exports, custos
conciliados e backend `openai_api` em modalidade Batch.

## Perfil C: Gemma 4 em quatro GPUs

Instale o extra local:

```bash
python -m pip install -e '.[dev,hf,local]'
```

Run:

```bash
.venv/bin/corpus2instruct run \
  --dataset costadev00/wiki-brazil \
  --documents 20 \
  --language pt-BR \
  --id-field __row_index__ \
  --profile wikipedia_ptbr \
  --max-attempts 5 \
  --run-dir runs/wiki-brazil-matrix-20docs
```

Defaults aplicados ao checkpoint
`google/gemma-4-31B-it-qat-w4a16-ct`:

```text
context_window=262144
max_input_tokens=258048
max_output_tokens=4096
tensor_parallel_size=4
quantization=compressed-tensors
kv_cache_dtype=fp8
max_num_batched_tokens=16384
max_num_seqs=1
enable_chunked_prefill=true
enable_prefix_caching=true
max_inflight_requests=1
```

O plano v3 entrega todas as seções do documento até
`max_input_tokens`. Não use redução de janela como correção silenciosa para OOM;
diagnostique primeiro parâmetros do vLLM e memória disponível.

## Smoke real obrigatório do documento Brasil

O repositório contém uma configuração isolada para o registro real `id=0`,
`title=Brasil`, do snapshot histórico. Ela referencia o corpus existente sem
alterar a run de origem.

```bash
SMOKE_RUN=runs/smoke-gemma4-matrix-brasil-25-<sufixo-novo>

.venv/bin/corpus2instruct plan \
  --config smoke/gemma4-wikipedia-brasil-matrix.json \
  --run-dir "$SMOKE_RUN"

.venv/bin/corpus2instruct run \
  --plan "$SMOKE_RUN/plan.json"
```

Não passe `--smoke-models` nesse comando: `run --plan` já carrega o checkpoint
real e o mantém carregado entre rodadas. Um smoke válido exige 25 slots, pelo
menos uma tentativa `backend=vllm_local` por slot, nenhum slot pending/exhausted
e status final `completed`.

## Estados e retries

`applicable=false` só é válido com
`reason=insufficient_source_support`. Isso transforma o par em `skipped`, sem
candidato e sem nova tentativa.

Erros do backend, JSON/schema inválido e rejeições de qualidade tentam de novo
o mesmo par até `--max-attempts`. A run:

- termina `completed` se todos os slots forem `accepted` ou `skipped`;
- termina `partial` se algum slot esgotar tentativas;
- continua processando outros pares quando uma célula falha.

## Acompanhamento e retomada

```bash
.venv/bin/corpus2instruct status runs/minha-run
.venv/bin/corpus2instruct status runs/minha-run --watch --interval 10
.venv/bin/corpus2instruct dashboard runs/minha-run --host 127.0.0.1 --port 8765
.venv/bin/corpus2instruct run --resume runs/minha-run
```

Comparação de runs isoladas, por exemplo Gemma e OpenAI em paralelo:

```bash
.venv/bin/corpus2instruct dashboard \
  runs/gemma-producao runs/openai-producao \
  --host 127.0.0.1 --port 8765
```

Em runs OpenAI, `progress.json`, `report.json` e o dashboard mostram gasto real,
reservado e projetado, saldo, cache hit, reasoning tokens, custo por task,
latência, retries e estado dos batches. O diretório `api_batches/` preserva os
JSONL submetidos, resultados e erros; `run.db` permanece a fonte de verdade.

Retomar uma run Batch consulta primeiro os IDs remotos e a metadata
`run_id`/`batch_key`, baixa arquivos atomicamente e só retenta requests
explicitamente falhos, expirados ou ausentes:

```bash
.venv/bin/corpus2instruct run --resume runs/openai-producao
.venv/bin/corpus2instruct status runs/openai-producao --watch --interval 30
```

Slots `accepted` e `skipped` são terminais e não são chamados novamente.
Checkpoints e retomada são idempotentes.

Depois de uma mudança explícita de validator, respostas armazenadas de slots
ainda pendentes podem ser reprocessadas sem nova chamada paga:

```bash
.venv/bin/corpus2instruct revalidate runs/openai-producao --task reasoning
.venv/bin/corpus2instruct run --resume runs/openai-producao
```

Esse comando não altera respostas aceitas, não chama a API e registra um evento
de auditoria para cada conversão.

## Planejar com arquivo de configuração

```bash
.venv/bin/corpus2instruct validate --config config.json
.venv/bin/corpus2instruct plan --config config.json --run-dir runs/minha-run
.venv/bin/corpus2instruct run --plan runs/minha-run/plan.json
```

O plano só executa quando seu hash corresponde à configuração resolvida.

## Conferência e exports

```bash
.venv/bin/corpus2instruct inspect runs/minha-run --limit 25
.venv/bin/corpus2instruct checkpoint runs/minha-run
.venv/bin/corpus2instruct export runs/minha-run
```

Os três formatos contêm somente candidatos aceitos:

```text
exports/messages/train.jsonl
exports/prompt_completion/train.jsonl
exports/alpaca/train.jsonl
```

Skips aparecem no banco, progresso, relatório e `generation_info.json`, nunca
nos exports SFT.

## Publicação

```bash
export HF_TOKEN=<token>
.venv/bin/corpus2instruct publish runs/minha-run --repo-id owner/dataset
```

Por padrão a publicação é privada. Runs `partial` não são publicadas pelo fluxo
direto.

## Fluxos históricos

Configurações e planos v1/v2 continuam retomáveis. Seus campos
`--examples`, `--per-document-*`, `--reserve-fraction`,
`--same-document-attempts` e `--attempt-multiplier` pertencem exclusivamente à
semântica legada e não são aceitos para novas runs matriciais. Os números
documentados em `formalizacao-pipeline.md` e `artigo-pipeline-sft.tex` não foram
recalculados.
