# Geração a partir de pares atribuídos (receita `assigned-v1`)

Este modo gera instruções de SFT para o CutIA a partir de uma base que já chega
selecionada por diversidade, pré-rotulada e materializada por um processo
externo. Cada linha traz o documento e a lista de tarefas atribuídas a ele. A
execução gera **um candidato por par (documento, tarefa) recebido**, sem
seleção, classificador, pré-rotulagem ou expansão para todas as tarefas. O
gerador nunca acrescenta ou troca uma tarefa.

O modo legado (`document_task_matrix`, plano v3, receita `legacy-v3`) continua
disponível e reproduzível como baseline.

## Contrato de entrada

Uma linha real da base (Carolina, export do `dataset-task-labeler`):

```json
{"id": "c1aa9363…", "title": "Dia Nacional do Futebol", "text": "O Dia Nacional do Futebol é celebrado…",
 "meta": "", "__source__": "wikipedia", "subset": "default", "prompt_id": "",
 "sft_applicable_tasks": ["definition", "closed_qa", "summarization", "…", "intent_classification"]}
```

| Campo | Origem padrão | Uso |
|---|---|---|
| identificador | `id` (`source.field_map.id`) | obrigatório; rastreia o documento até o export |
| texto | `text`, ou um arquivo indicado por `input_contract.text_ref_field` | contexto da geração |
| título e seções | `title`, `sections` | opcionais; o título vai ao gerador como `titulo` |
| tarefas | `input_contract.task_field` (`sft_applicable_tasks`) | lista de IDs; `[]` produz zero chamadas |
| variantes | `input_contract.variant_field` | opcional: `{"tarefa": "chave"}`; senão o código escolhe |
| dificuldade | `input_contract.difficulty_field` | opcional: `easy`, `medium` ou `hard` |

As demais colunas ficam nos metadados do documento. `generator_metadata_fields`
pode repassar algumas delas ao gerador.

`input_contract.task_ids` declara os IDs que a base pode conter. Sem ele, os
IDs vêm de `taxonomy_version`:

- `task-labels-v2` (padrão) é a taxonomia atual do rotulador, que rotula
  direto o catálogo revisado.
- `task-labels-v1` cobre as bases rotuladas antes dela, com os 25 IDs
  originais, entre eles `short_answer` e `structured_extraction`.

Qualquer violação interrompe o planejamento **antes de qualquer chamada**, apaga
o diretório da run e aponta linha, documento e código:

| Código | Situação |
|---|---|
| `missing_task_list` | coluna ausente ou `null` |
| `invalid_task_list` | valor que não é lista de strings |
| `unknown_task` | ID fora do contrato da base |
| `missing_document_id`, `duplicate_document_id` | identificador ausente ou repetido |
| `missing_text`, `unreadable_text_ref` | documento com tarefas e sem texto legível |
| `invalid_variant`, `invalid_difficulty` | valor opcional fora do catálogo |

IDs históricos continuam interpretáveis: numa base `task-labels-v1`,
`short_answer` vira `closed_qa` e `structured_extraction` vira
`information_extraction`. O par é deduplicado antes de agendar: uma linha com
`closed_qa` e `short_answer` gera um único par, e o slot guarda os IDs de origem
em `source_task_ids`. As tarefas novas (`numerical_reasoning`,
`procedural_qa`) só são ativadas quando o contrato da base as contém, como na
`task-labels-v2`.

## Execução

Para o pool CutIA rotulado com o Muse, use o
[procedimento de geração](geracao-cutia.md). O helper
`tools/prepare_cutia_generation.py` substitui a fonte de exemplo pela revisão
rotulada publicada, fixada por SHA. Sem `--template`, ele usa
`configs/cutia-sft-v1.local.example.json`: a inferência principal do
`cutia-sft-v1` será local, com vLLM em uma DGX H100. O checkpoint gerador ainda
será escolhido, e o acesso à máquina não é presumido.

Fluxo principal: rótulos publicados -> configuração local -> `plan` -> `run` ->
exports automáticos -> conferência/publicação. A execução CutIA usa o train
completo, com 300.000 documentos e 5.863.803 pares atribuídos.

Prepare a configuração sem iniciar inferência. O ambiente precisa do projeto
e do pacote separado `dataset_task_labeler`, importado pelo helper:

```bash
.venv/bin/python -m pip install -e '.[hf,local]' -e tools/dataset_task_labeler
.venv/bin/python tools/prepare_cutia_generation.py \
  --labeler-work-dir docs/evidence/local/runs/cutia-sft-base-pool-v1-labels-v2 \
  --output runs/cutia-generation-v1/config.json
```

O placeholder `/CAMINHO/LOCAL/DO/MODELO` deixa essa configuração em rascunho;
`plan`/`run` exigem sua substituição pelo checkpoint local escolhido. Se a
escolha já tiver sido feita, passe `--local-model /caminho/checkpoint` na
preparação. O modelo gerador é lido de `generation` na configuração. O exemplo
traz paralelismo tensorial 8 e limites provisórios de 32.768 tokens de contexto,
16.384 de entrada e 16.384 de saída: ajuste esses valores à memória, ao contexto
e à compatibilidade do checkpoint no hardware real antes de planejar.

Depois da escolha e dos ajustes, na máquina de geração:

```bash
.venv/bin/corpus2instruct doctor -c runs/cutia-generation-v1/config.json
.venv/bin/corpus2instruct plan -c runs/cutia-generation-v1/config.json --run-dir runs/cutia-generation-v1/run
.venv/bin/corpus2instruct run --plan runs/cutia-generation-v1/run/plan.json
```

`doctor` sem `--smoke-models` inspeciona o ambiente sem carregar o modelo.
`plan` já valida a entrada completa; o comando
`check-input -c runs/cutia-generation-v1/config.json` é opcional para um
diagnóstico separado.
Ao terminar com `completed`, `run` gera os exports automaticamente. O comando
`export` serve para regenerar essa saída a partir dos aceitos, sem inferência.
Se precisar retomar após encerrar a execução anterior, use
`corpus2instruct run --resume runs/cutia-generation-v1/run` no mesmo ambiente.
A inferência local não usa `OPENAI_API_KEY` nem orçamento de API em dólares;
Hugging Face é usado na
preparação da base fixada por SHA e na publicação, com `HF_ORG_TOKEN`.
O template local identifica a entrega como `cutia-sft-v1` e configura o destino
privado `br-llm-data/cutia-sft-v1`.

`smoke/cutia-assigned-v1.example.json` é um smoke histórico explícito de OpenAI,
nomeado `cutia-assigned-v1-api-smoke`, sem destino de entrega final. Ele não
seleciona o gerador da execução principal. Os backends disponíveis, a retomada
e `revalidate` usam o mesmo parser, renderer e revisor da receita.

`plan.json` (plano v4, `planning_mode=assigned_pairs`, `recipe=assigned-v1`)
fixa em `contract` o contrato de entrada, o catálogo, os aliases, o gerador e o
aluno: checkpoint (`Qwen/Qwen3-4B-Instruct-2507`), revisão, sha256 do chat
template e `reasoning_style=think`. Configurações antigas que fixam
`reasoning_style=direct` preservam sua apresentação anterior.

## Catálogo revisado

| Nº | Tarefa | Variantes atribuídas pelo código | Resposta do aluno |
|---|---|---|---|
| 1 | `definition` | — | definição curta |
| 2 + 13 | `closed_qa` | com ou sem passagem | resposta factual curta |
| 3 | `summarization` | sem limite, 50 ou 80 palavras | resumo da passagem visível |
| 4 + 10 | `information_extraction` | `pares` ou `objeto_json` | `campo = valor; …` ou objeto JSON sem cerca |
| 5 | `comparison` | — | comparação; passagem quando o eixo depende do recorte |
| 6 | `classification` | — | um rótulo exibido |
| 7 | `timeline` | 2 a 5 eventos, escolhidos pelo gerador | `data — evento` por linha |
| 8 | `rewrite` | encurtar, registro, duas frases | reescrita |
| 9 | `concept_explanation` | — | explicação da relação |
| 11 | `fact_checking` | verdadeira ou falsa | veredito e justificativa curta |
| 12 | `taxonomy` | — | `categoria: itens` por linha |
| 14 | `didactic_explanation` | — | explicação adaptada ao público nomeado |
| 15 | `reasoning` | IDs históricos com/sem justificativa | raciocínio detalhado em `<think>`, seguido da conclusão |
| 16 | `multiple_choice_exact` | 4 ou 5 opções × `C` ou `C.` | letra calculada após a permutação |
| 17 | `binary_qa_exact` | Sim ou Não | `Sim` / `Não` |
| 18 | `textual_entailment` | binária ou ternária × classe | `Sim`/`Não` ou `Implicação`/`Contradição`/`Nenhuma` |
| 19 | `semantic_similarity` | nota 1 a 5 | número; rubrica no pedido |
| 20 | `extractive_qa` | — | span literal e contíguo da passagem |
| 21 | `causal_multiple_choice` | causa ou efeito × `C` ou `C.` | letra |
| 22 | `brazilian_cultural_choice` | `C` ou `C.`; 5 opções se o documento permitir | letra |
| 23 | `fact_verification_exact` | estado × `Sim/Não/Nenhuma` ou `Verdadeiro/Falso/Nenhum` | rótulo do perfil |
| 24 | `sentiment_exact` | binária ou ternária | `positiva` / `neutra` / `negativa` |
| 25 | `intent_classification` | — | um dos 18 cenários do registro MASSIVE |
| nova | `numerical_reasoning` | diferença, proporção, variação percentual | derivação verificável em `<think>`, seguida do valor calculado pelo código |
| nova | `procedural_qa` | — | etapas em ordem |

O planejador percorre cada tarefa por uma permutação semeada do seu espaço de
variantes, o que equilibra classes, aridades e formatos entre documentos. As
retentativas reutilizam a variante e a permutação do mesmo par.

No perfil atual `reasoning_style=think`, as duas tarefas de raciocínio exigem
exatamente um bloco `<think>...</think>` não vazio, seguido da resposta final.
Isso vale inclusive para o ID histórico `reasoning/justificativa=nao`: ele não
dispensa mais o bloco no perfil atual. As outras 23 tarefas continuam sem tags.
O gerador recebe instruções para desenvolver todas as premissas e inferências
necessárias, sem o antigo limite de justificativa breve e sem alongar a solução
com repetições ou informações não sustentadas. Em `numerical_reasoning`, a
derivação é construída pelo código com os mesmos operandos, fórmula, denominador
e arredondamento usados para calcular o gabarito.

## Requisição ao gerador

- **System:** um texto curto e comum às 25 tarefas (o sugerido no plano de
  trabalho). Por ser idêntico, ele mantém o prefixo de cache entre as tarefas
  do mesmo documento.
- **User:** JSON que começa por `source_excerpt` e `context_truncated` e segue
  com `titulo`, `task`, `variante`, `dificuldade`, `formato_resposta` e
  `instrucoes`. O bloco `instrucoes` traz estímulo visível, comportamento
  solicitado, campos e uma demonstração sintética, escolhida de forma
  determinística entre domínios variados. No retry, `correcao` indica o campo
  que falhou.
- **Schema:** união discriminada por `applicable`, por tarefa e variante,
  estrita (todos os campos obrigatórios, sem `additionalProperties`) e **sem
  `evidence`**. O inaplicável é `{"applicable": false, "reason":
  "insufficient_source_support"}` e fecha o slot como `skipped`. O `risk`
  declarado pelo gerador fica só nos metadados.

## Conversa do aluno

O código monta a conversa: a mensagem de sistema do aluno
(`student.system_prompt`, padrão “Responda em português brasileiro.”), o
pedido e a resposta. O valor canônico fica separado da apresentação. Nas
escolhas, o gerador marca a opção correta por ID; o código confere a coerência
com `correct_option_id`, embaralha com semente estável, calcula a letra e
escreve `C` ou `C.` conforme o pedido visível. `is_correct`, IDs e metadados
das opções não entram no treino. Na tarefa numérica, o gabarito é calculado em
código, com denominador e arredondamento definidos (meio para cima). Os dois
exemplos de `tests/fixtures/assigned/` são reproduzidos exatamente no estilo
histórico `direct`; o perfil atual acrescenta o bloco exigido nas tarefas de
raciocínio.

## Revisão de formato e retentativas

A revisão olha só o payload e o contrato. Ela dispensa o documento de origem,
offsets, citações, buscas de suporte, regex semântica e juiz LLM. O status
registrado expressa conformidade de formato: um payload bem formado pode conter
erro factual.

A revisão de formato e a deduplicação rodam em CPU, com um único modelo gerador.
Os campos `evaluation.llm` e `evaluation.routing` permanecem na configuração
por compatibilidade com execuções antigas e são ignorados por `assigned-v1`.
Eles não carregam um segundo modelo nem ativam juiz factual. `student.checkpoint`
registra a proveniência do aluno; também não aciona outra inferência.

Ela verifica:

- envelope, tipos, campos obrigatórios e enums;
- ordem das roles e system do aluno;
- ausência de marcadores técnicos, campos privados e opções marcadas;
- bloco de raciocínio único e não vazio, seguido de resposta final, nas duas
  tarefas de raciocínio do perfil `think`; tags são rejeitadas nas outras tarefas;
- quantidade e unicidade de opções e remapeamento após a permutação;
- span contíguo na passagem renderizada;
- JSON interno parseável, com as chaves pedidas;
- contagem de eventos e limite de palavras.

Menções naturais a “o texto” só são recusadas quando não há estímulo visível.

| Tipo de falha (`attempts.failure_kind`) | Efeito |
|---|---|
| `format` | código e campo (`format:answer_not_in_passage@answer`); retry limitado no mesmo slot, com a dica do campo |
| `transport` | erro do backend, guardado à parte; retry no mesmo slot |
| `duplicate` | conversa idêntica a uma já aceita; contada à parte das rejeições de formato |
| `interrupted` | requisição em voo numa interrupção; nunca é reenviada com o mesmo ID |

`report.json` e `exports/generation_info.json` trazem `attempt_outcomes`, cuja
soma é o total de tentativas, e `failure_codes`. Um slot aceito ou `skipped`
nunca gera uma segunda linha.

## Entrega ao passo 5

`checkpoints/` e `exports/` contêm só conversas aceitas, com `document_id`,
`task`, `variant`, `source_task_ids`, `difficulty` e o gerador. A chave
`evidence` é omitida por completo, inclusive quando estaria vazia.
`generation_info.json` traz diagnósticos de distribuição, não filtros por
item:

- classes por tarefa;
- variantes;
- letra correta por aridade;
- taxa de alternativa correta mais longa, a comparar com o diagnóstico do
  Canarinho 2.0 (641 de 1.750);
- pares idênticos.

## Baseline, comparação A/B e regressão

```bash
.venv/bin/corpus2instruct export-prompts --recipe legacy-v3 --output docs/prompts-25-tarefas.json
.venv/bin/corpus2instruct export-prompts --recipe assigned-v1 --output docs/prompts-assigned-v1.json
```

A primeira reproduz as requisições revisadas do baseline. A segunda renderiza
uma requisição por tarefa sobre uma fonte fictícia. Para cada tarefa, ela traz
lado a lado prompt, modelo Pydantic, parser, renderer e validador da receita
revisada e da(s) tarefa(s) legada(s) correspondente(s). Os testes de
`tests/test_assigned.py` comparam as duas exportações com os arquivos de
`docs/`.

## Fora deste escopo

Ficam para o experimento posterior do LLMBR o treino, a avaliação pós-SFT e os
perfis de runner: PoETa, ENEM, BLUEX, ASSIN, FaQuAD, MKQA, BoolQ, VitaminC,
MASSIVE, QA-NARIM, Canarinho, L-QA-NARIM, Fabio e Claude. Um perfil de runner
só deve ser implementado depois de inspecionar o contrato ou uma fixture
autorizada do runner, com revisão, task IDs, template, modo de pontuação,
shots e parser congelados.
