# Guia de execução

Novas execuções usam o plano matricial v3. O volume não é informado por
`--examples`: ele é derivado de documentos selecionados × tasks habilitadas.

## Pre-checks

```bash
source .venv/bin/activate
.venv/bin/sft-dataset plugins
.venv/bin/sft-dataset run --help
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
.venv/bin/sft-dataset preflight \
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
.venv/bin/sft-dataset preflight \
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
.venv/bin/sft-dataset run \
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

## Perfil B: API externa

```bash
python -m pip install -e '.[dev,hf,openai]'
export OPENAI_API_KEY=<chave>

.venv/bin/sft-dataset run \
  --dataset costadev00/wiki-brazil \
  --documents 20 \
  --language pt-BR \
  --id-field __row_index__ \
  --profile wikipedia_ptbr \
  --generator-plugin openai_compatible \
  --model <modelo-do-endpoint> \
  --generator-param base_url=https://api.openai.com/v1 \
  --generator-param api_key_env=OPENAI_API_KEY \
  --max-attempts 3 \
  --run-dir runs/api-matrix-20docs
```

## Perfil C: Gemma 4 em quatro GPUs

Instale o extra local:

```bash
python -m pip install -e '.[dev,hf,local]'
```

Run:

```bash
.venv/bin/sft-dataset run \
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

.venv/bin/sft-dataset plan \
  --config smoke/gemma4-wikipedia-brasil-matrix.json \
  --run-dir "$SMOKE_RUN"

.venv/bin/sft-dataset run \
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
.venv/bin/sft-dataset status runs/minha-run
.venv/bin/sft-dataset status runs/minha-run --watch --interval 10
.venv/bin/sft-dataset dashboard runs/minha-run --host 127.0.0.1 --port 8765
.venv/bin/sft-dataset run --resume runs/minha-run
```

Slots `accepted` e `skipped` são terminais e não são chamados novamente.
Checkpoints e retomada são idempotentes.

## Planejar com arquivo de configuração

```bash
.venv/bin/sft-dataset validate --config config.json
.venv/bin/sft-dataset plan --config config.json --run-dir runs/minha-run
.venv/bin/sft-dataset run --plan runs/minha-run/plan.json
```

O plano só executa quando seu hash corresponde à configuração resolvida.

## Conferência e exports

```bash
.venv/bin/sft-dataset inspect runs/minha-run --limit 25
.venv/bin/sft-dataset checkpoint runs/minha-run
.venv/bin/sft-dataset export runs/minha-run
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
.venv/bin/sft-dataset publish runs/minha-run --repo-id owner/dataset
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
