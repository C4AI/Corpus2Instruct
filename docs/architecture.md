# Arquitetura

O fluxo atual do `sft-dataset-creator` usa um plano v3 identificado por
`planning_mode=document_task_matrix`. Planos v1/v2 continuam carregando por um
ramo legado e não são migrados implicitamente.

## Visão geral

```text
source scan
  -> seleção determinística de documentos
  -> produto cartesiano documentos × tasks
  -> requests independentes com documento completo
  -> parse e validação Pydantic estrita
  -> avaliação determinística
  -> accepted | skipped | retry
  -> checkpoints e exports somente de accepted
```

`run.db` é a fonte transacional da verdade para a execução. `plan.json` registra
identidade e totais derivados; ele não substitui a contagem real de slots no
banco.

## Configuração e compatibilidade

Há duas variantes:

- configuração legada, usada por planos v1/v2, com `target.examples`,
  composição ponderada, limites por documento e reservas;
- configuração matricial, com marcador explícito
  `planning_mode=document_task_matrix`, lista de tasks e tentativas por par.

O loader faz dispatch pelo marcador. A variante legada não recebe defaults v3,
preservando seu JSON canônico e seu hash. Retomadas antigas mantêm exatamente a
semântica com que foram planejadas.

## Planejamento matricial

O planner v3:

1. normaliza e filtra o corpus;
2. exige seleção por contagem ou fração;
3. marca todos os documentos selecionados como `primary`;
4. ordena documentos deterministicamente;
5. para cada documento, emite uma task de cada vez na ordem canônica;
6. atribui uma dificuldade a cada slot, na rotação determinística
   25% `easy`, 50% `medium`, 25% `hard`;
7. verifica quantidade e unicidade de cada `(document_id, task)`;
8. grava snapshot, banco, config, plano e manifesto.

Para `D` documentos e `T` tasks:

```text
slots = planned_pairs = initial_requests = D × T
max_requests = planned_pairs × max_attempts
```

Não há reserva, substituição de documento nem multiplicação por dificuldade.
Não existe índice SQL `UNIQUE(document_id, task)` global, porque ele poderia
invalidar bancos legados com outra semântica; a unicidade é validada pelo
planner v3.

`plan.json` registra:

- `version=3`;
- `planning_mode=document_task_matrix`;
- `task_names`;
- `tasks_per_document`;
- `planned_pairs`;
- `initial_requests`;
- `max_requests`.

## Documento e orçamento de contexto

No plano v3, o snapshot preserva todas as seções, IDs e offsets do documento.
O engine não seleciona um chunk por slot. A task renderiza todas as seções no
`source_excerpt` oculto e usa o contador de tokens do backend para respeitar
`generation.max_input_tokens`.

- documento inteiro cabe: `context_truncated=false`;
- orçamento exige corte: `context_truncated=true`, mantendo o prefixo máximo
  verificável por seção.

`source_excerpt` existe apenas no prompt de geração. Quando uma task exige
passagem, premissa ou contexto visível, o payload validado contém esse estímulo
e o user final o recebe explicitamente. Referências deícticas à fonte oculta
continuam proibidas.

## Tasks e payload discriminado

As 25 tasks compartilham uma resposta discriminada:

```json
{"applicable": false, "reason": "insufficient_source_support"}
```

ou um payload completo com `applicable=true`. Cada task possui schema e modelo
Pydantic estritos. O mesmo modelo que produz o JSON Schema para o backend
valida novamente a resposta recebida; structured output do backend não é
tratado como prova de validade.

Os validadores cobrem:

- enums com full match e sem coerção;
- número, ordem e unicidade de alternativas;
- resposta pertencente ao conjunto permitido;
- evidências e quotes literais por alternativa;
- passagens/contextos visíveis copiados da fonte;
- resposta extrativa como span contíguo e não vazio;
- causalidade explicitamente evidenciada;
- âncora brasileira na task cultural;
- exatamente `system`, `user`, `assistant`;
- ausência de `<think>` nas 24 tasks comuns;
- bloco `<think>` e resposta final em `reasoning`;
- ausência de referência à fonte oculta.

As falsas hipóteses controladas de entailment/fact verification aparecem como
estímulos do user, não como afirmações factuais do assistant.

## Evidências

Uma evidência final contém:

- `document_id`;
- `section_id`;
- `start`;
- `end`;
- `quote`.

O quote deve existir literalmente na seção. Quando o modelo fornece quote
literal com offsets imprecisos, o parser pode localizar o quote na seção e
materializar offsets corretos; quotes ausentes ou não literais são rejeitados.
Alternativas preservam sua associação própria com evidências no payload de
metadados, além dos spans usados pelo avaliador comum.

## Estado e idempotência

Estados de slot:

- `pending`: elegível para chamada;
- `accepted`: candidato terminal exportável;
- `skipped`: terminal sem candidato;
- `exhausted`: derivado de `pending` com tentativas esgotadas.

`pending_slots` consulta apenas `pending`. Gravar um skip registra, na mesma
transação, tentativa, backend/modelo, motivo e estado terminal. Checkpoints
deduplicam por candidato/formato/split. Na retomada:

1. candidatos gerados e ainda não avaliados são avaliados;
2. `accepted` e `skipped` nunca são chamados novamente;
3. o próximo attempt de um slot continua no mesmo `(document_id, task)`.

Falhas de uma célula não interrompem o processamento dos demais pares. Uma run
é `completed` quando `accepted + skipped == planned_pairs`; se houver slot
esgotado, termina `partial`.

## Backends

| Backend | Uso |
| --- | --- |
| `fake` | testes CPU/CI e injeção determinística de falhas |
| `openai_compatible` | endpoint HTTP de chat completions |
| `vllm_local` | modelo local em subprocesso isolado |

O fake implementa os 25 contratos, span extrativo literal, skip forçado e
falhas/rejeições por tentativa. Ele não substitui o smoke real.

O preset do Gemma 4 31B QAT mantém:

```text
max_model_len=262144
max_input_tokens=258048
max_output_tokens=4096
tensor_parallel_size=4
quantization=compressed-tensors
kv_cache_dtype=fp8
max_num_seqs=1
enable_chunked_prefill=true
max_inflight_requests=1
```

O backend persiste sua identidade em cada tentativa, inclusive em slots
`skipped`.

## Avaliação e exports

Depois da validação específica da task, o avaliador aplica defesa em
profundidade: roles, campos vazios, evidências, offsets, duplicatas, tags de
reasoning e referências ocultas.

Somente `accepted_candidates()` alimenta:

- checkpoints;
- `messages`;
- `prompt_completion`;
- `alpaca`.

`generation_info.json` registra tasks habilitadas, pares planejados, aceitos e
pulados. `report.json` inclui:

- `planned_pairs`;
- `accepted_examples`;
- `skipped_pairs`;
- `exhausted_pairs`;
- `attempted_calls`;
- skips por task;
- skips por motivo.

Progresso e dashboard usam slots finalizados (`accepted + skipped`) sobre o
total real do banco.

## Estrutura de uma run

```text
runs/<run-id>/
  config.resolved.json
  manifest.json
  plan.json
  corpus-index.jsonl
  corpus-selected/
    documents-000000.jsonl
  run.db
  progress.json
  report.json
  checkpoints/
  exports/
```

## Extensões

Entry points públicos:

- `sft_dataset_creator.sources`;
- `sft_dataset_creator.tasks`;
- `sft_dataset_creator.backends`;
- `sft_dataset_creator.evaluators`;
- `sft_dataset_creator.exporters`.

Uma extensão de task deve respeitar a interface de request, payload aplicável
ou inaplicável e candidato com três roles. A ordem canônica das built-ins não é
derivada da ordenação alfabética do registro.
