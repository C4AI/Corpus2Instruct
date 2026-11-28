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
[procedimento de geração](geracao-cutia.txt). O helper
`tools/prepare_cutia_generation.py` substitui a fonte de exemplo pela revisão
rotulada publicada, fixada por SHA, e mantém os parâmetros do gerador do
template escolhido. O exemplo abaixo descreve a estrutura genérica da receita.

```bash
.venv/bin/sft-dataset check-input -c smoke/cutia-assigned-v1.example.json
.venv/bin/sft-dataset plan -c smoke/cutia-assigned-v1.example.json --run-dir runs/cutia-assigned-v1
.venv/bin/sft-dataset run --plan runs/cutia-assigned-v1/plan.json
.venv/bin/sft-dataset run --resume runs/cutia-assigned-v1
```

O modelo gerador é lido de `generation` na configuração. O exemplo usa o
vencedor da avaliação (`gpt-5.6-terra`, em `runs/openai-bakeoff-20260724-report.json`).
Fake, online, Batch, retomada e `revalidate` passam pelo mesmo parser, renderer
e revisor, com o mesmo resultado.

`plan.json` (plano v4, `planning_mode=assigned_pairs`, `recipe=assigned-v1`)
fixa em `contract` o contrato de entrada, o catálogo, os aliases, o gerador e o
aluno: checkpoint (`Qwen/Qwen3-4B-Instruct-2507`), revisão, sha256 do chat
template e `reasoning_style=direct`.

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
| 15 | `reasoning` | com ou sem justificativa | conclusão em texto normal |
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
| nova | `numerical_reasoning` | diferença, proporção, variação percentual | valor calculado pelo código |
| nova | `procedural_qa` | — | etapas em ordem |

O planejador percorre cada tarefa por uma permutação semeada do seu espaço de
variantes, o que equilibra classes, aridades e formatos entre documentos. As
retentativas reutilizam a variante e a permutação do mesmo par.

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
exemplos de `tests/fixtures/assigned/` são reproduzidos exatamente.

## Revisão de formato e retentativas

A revisão olha só o payload e o contrato. Ela dispensa o documento de origem,
offsets, citações, buscas de suporte, regex semântica e juiz LLM. O status
registrado expressa conformidade de formato: um payload bem formado pode conter
erro factual.

Ela verifica:

- envelope, tipos, campos obrigatórios e enums;
- ordem das roles e system do aluno;
- ausência de marcadores técnicos, campos privados, opções marcadas e tags de
  pensamento;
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
.venv/bin/sft-dataset export-prompts --recipe legacy-v3 --output docs/prompts-25-tarefas.json
.venv/bin/sft-dataset export-prompts --recipe assigned-v1 --output docs/prompts-assigned-v1.json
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
