# Arquitetura

Este documento descreve o modo matricial do Corpus2Instruct, com plano v3 identificado por
`planning_mode=document_task_matrix`. Planos v1/v2 continuam carregando por um
ramo legado e não são migrados implicitamente.

O fluxo atual com tarefas atribuídas pelos rótulos está em
[Tarefas e contratos](assigned-pairs.md).

## Visão geral

```mermaid
flowchart LR
    A[Leitura da fonte] --> B[Seleção determinística]
    B --> C[Documentos × tarefas]
    C --> D[Geração com documento completo]
    D --> E[Parse e validação estrita]
    E --> F[Avaliação determinística]
    F --> G{Resultado}
    G -->|accepted| H[Checkpoints e exports]
    G -->|skipped| I[Terminal sem exemplo]
    G -->|retry| D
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
- `require_evidence=false` nos novos planos;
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
- passagens, premissas e contextos visíveis como texto simples;
- resposta extrativa como trecho contíguo e não vazio da passagem exibida;
- exatamente `system`, `user`, `assistant`;
- ausência de `<think>` nas 24 tasks comuns;
- bloco `<think>` e resposta final em `reasoning`;
- ausência de referência à fonte oculta.

Essas regras de uma única tarefa com tags descrevem o baseline legado. No
perfil atual `assigned-v1` com `student.reasoning_style=think`, tanto
`reasoning` quanto `numerical_reasoning` exigem um bloco `<think>...</think>`
não vazio seguido de resposta final. O código acrescenta os delimitadores e,
na tarefa numérica, constrói e confere a derivação e o gabarito. As outras 23
tarefas rejeitam as tags. Configurações antigas com estilo `direct` mantêm a
apresentação anterior.

As falsas hipóteses controladas de entailment/fact verification aparecem como
estímulos do user, não como afirmações factuais do assistant.

## Suporte factual

Os novos planos reservam a verificação de suporte factual para uma futura
etapa de LLM-as-a-Judge. O documento continua disponível como contexto para
a geração. O campo `evidence` da exportação fica vazio nessas execuções para
preservar a estrutura dos arquivos exportados.

Planos históricos usam `require_evidence=true` por padrão ao carregar. Esse
contrato valida a ocorrência literal das citações, sua localização e as regras
de evidência de cada tarefa, inclusive ao retomar batches em andamento.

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
| `openai_api` | Responses API oficial, online ou Batch, com Structured Outputs |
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

### OpenAI oficial

`openai_api` não compartilha resolução de endpoint com
`openai_compatible`: usa sempre `https://api.openai.com/v1` e lê somente o nome
fixo `OPENAI_API_KEY`; outro nome de variável é rejeitado pela configuração.
Requests online usam concorrência quatro. Requests Batch são agrupados por
limites de quantidade e tokens, com até dois batches ativos.

O custo é contabilizado em microdólares inteiros a partir do snapshot de preço
presente em `generation.params`. Antes do despacho, uma transação SQLite
confere:

```text
custo_real + custo_reservado + próxima_reserva <= budget_stop
```

Depois do usage real, a reserva deixa de compor o projetado. Tokens comuns,
cached, cache write, output e reasoning são persistidos separadamente;
reasoning aparece nas métricas, mas não é cobrado novamente além do total de
output informado pela API.

`remote_batches` guarda a chave determinística, IDs remoto/de arquivos, status,
contadores, timestamps e custos. Os artefatos correspondentes vivem em
`api_batches/`. Em resume, a metadata remota permite reencontrar um batch até
quando a queda ocorreu depois da criação remota e antes da gravação do ID
local. O casamento de resultados é sempre `custom_id=request_id`.

Para `reasoning`, o transporte troca temporariamente as tags por marcadores de
justificativa pública compatíveis com Structured Outputs e restaura o contrato
canônico `<think>...</think>` antes da validação. Isso não expõe raciocínio
privado nem muda candidates, schemas internos ou exports. As outras 24 tasks
continuam rejeitando qualquer tag `<think>`.

## Avaliação e exports

Depois da validação específica da tarefa, o avaliador verifica a ordem e o
conteúdo das mensagens, campos vazios, duplicatas, formato do raciocínio e
referências à fonte oculta. Nos planos históricos, ele também valida as
evidências e suas posições no documento.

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
total real do banco. Para OpenAI, também expõem gasto real/reservado/projetado,
saldo, tokens/cache/reasoning, custo por task e batches. A visão multi-run lê
vários bancos isolados e os apresenta lado a lado sem escrever neles.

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
  api_batches/
  checkpoints/
  exports/
```

## Extensões

Entry points públicos:

- `corpus2instruct.sources`;
- `corpus2instruct.tasks`;
- `corpus2instruct.backends`;
- `corpus2instruct.evaluators`;
- `corpus2instruct.exporters`.

Uma extensão de task deve respeitar a interface de request, payload aplicável
ou inaplicável e candidato com três roles. A ordem canônica das built-ins não é
derivada da ordenação alfabética do registro.
