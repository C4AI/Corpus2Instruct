# Formatos de resposta do rotulador: `mask`, `ids` e `named`

Como o classificador de tarefas devolve suas 25 decisões, por que existem três
formatos, o que cada um mediu e por que a rotulagem publicada usa `named`.
Escrito em 03/12/2026 para o relatório e para quem retomar o trabalho. Fontes:
código em `tools/dataset_task_labeler/dataset_task_labeler/`
(`taxonomy.py`, `prompts.py`, `profiles.py`, `auto_evaluation.py`), teste de
formatos de 27/11 ([format_probe.py](formatos-resposta-rotulador/format_probe.py),
[format_probe.json](formatos-resposta-rotulador/format_probe.json)) e decisão do
piloto (`runs/carolina-task-labels-v1/pilot/automatic_decision.json`, valores
copiados em [report_data.json](separacao-dataset-base/dados/report_data.json)).

**Estado da documentação antes deste arquivo:** os formatos estavam definidos só
no código; o [rascunho LaTeX](../report.tex) (seção "Como pedir 25 decisões a
um modelo", linhas ~324–403, e `report_figures/fig_formats.png`) explica o
`named` e resume o teste; os `.md` apenas citam os nomes. O teste de formatos
estava apenas em `/tmp` e foi copiado para
[formatos-resposta-rotulador/](formatos-resposta-rotulador/).

## 1. O que é comum aos três

Uma chamada por documento decide, para cada uma das 25 tarefas, um dígito:
`0` inaplicável, `1` aplicável, `2` incerta. Em todos os formatos:

- **Prompt**: cabeçalho de anotador + escala 0/1/2 + regras gerais + as 25
  rubricas numeradas (`número. nome: critério`), tudo num **prefixo fixo** que o
  cache de prefixo do vLLM reaproveita; muda só a instrução de formato (fim do
  prompt de sistema) e o lembrete na mensagem do usuário, depois do documento.
- **Saída restrita por gramática**: *structured outputs* do vLLM com uma
  expressão regular por formato; o modelo não consegue escrever fora dela.
- **Decodificação gulosa**, raciocínio desligado (`enable_thinking=False`;
  no Muse, o prompt já termina no canal final ` to=user<|message|>` com
  `reasoning_strength=low`).
- **Internamente tudo vira uma máscara de 25 dígitos** (`parse_output`), que é o
  que se grava, se revisa e se avalia. A comparação entre formatos é, portanto,
  justa: muda só como o modelo escreve a resposta.
- **Revisão**: posições `2` vão ao revisor (Gemma 4 31B QAT, sempre em `named`),
  cujo valor substitui o `2`; o que continuar `2` é omitido da lista final.

## 2. Os três formatos

| | `mask` | `ids` | `named` |
|---|---|---|---|
| O que o modelo escreve | 25 dígitos seguidos | JSON com as listas de aplicáveis e incertas | 25 linhas `nome=dígito` |
| Exemplo | `0111101100…` (25) | `{"a":[1,2,3,5,8],"u":[7]}` | `definition=1`<br>`closed_qa=1`<br>… |
| Gramática (regex) | `[012]{25}` | `\{"a":LISTA,"u":LISTA\}`, LISTA = `[]` ou até 25 números de 1 a 25 separados por vírgula | `definition=[012]\nclosed_qa=[012]\n…` com os 25 nomes fixos, na ordem |
| Quem escreve o nome da tarefa | ninguém: posição implícita | o modelo escreve o número | **a gramática**: o modelo só escolhe o dígito |
| Tarefa ausente | — | inaplicável (`0`) | — |
| Tokens de saída medidos (Qwen3-8B) | 26 | ~50 (até ~75) | 141 |
| `max_tokens` configurado | 32 | 96 | 192 |
| Decodificação | `parse_mask` | `parse_ids`: número em `a` e em `u` ao mesmo tempo fica `2` (vai à revisão) | `parse_named`: confere nome e ordem de cada linha |

Texto exato pedido ao modelo (`prompts.py`):

- **mask**: "Formato da resposta: exatamente 25 dígitos (0, 1 ou 2), sem espaços
  nem separadores. O 1º dígito corresponde à tarefa 1, o 2º à tarefa 2, e assim
  por diante até o 25º, que corresponde à tarefa 25." Lembrete: "Responda
  somente com os 25 dígitos, na ordem das tarefas 1 a 25."
- **ids**: "Formato da resposta: JSON compacto {"a":[...],"u":[...]}, com os
  números das tarefas aplicáveis em "a" e os das incertas em "u", em ordem
  crescente e sem espaços. Tarefas ausentes das duas listas são inaplicáveis."
  Lembrete: "Responda somente com o JSON {"a":[...],"u":[...]}."
- **named**: "Formato da resposta: 25 linhas, uma por tarefa e na ordem das
  tarefas, no formato nome=dígito (0, 1 ou 2), sem espaços. Decida cada linha
  pelo critério daquela tarefa." Lembrete: "Responda somente com as 25 linhas
  nome=dígito, na ordem das tarefas 1 a 25."

Detalhes que o relatório pode precisar: a gramática do `ids` não impõe ordem
crescente nem ausência de repetição (o parser usa conjuntos); a do `named` é
literal, então nomes e quebras de linha são forçados e o custo extra é de
tokens, não de erro.

## 3. Por que três formatos: o teste de 27/11

A primeira versão usava `mask`, o formato mais barato. Um teste isolado
comparou os três no mesmo material: Qwen3-8B-FP8 (revisão padrão do script,
`220b46e3b2180893580a4454f21f22d3ebb187d3`), **uma GPU, 118 documentos** da
amostra de benchmark (menos de 30 mil caracteres), taxonomia v1, gramática e
decodificação gulosa como na ferramenta.

| Formato | Docs/s (1 GPU) | Saídas "constantes"¹ | Tokens de saída |
|---|---:|---:|---:|
| `mask` | 4,69 | **72,0%** | 26 |
| `ids` | 3,85 | 22,0% | 49,4 |
| `named` | 2,61 | **1,7%** | 141 |

¹ Métrica do script: fração de respostas cujos 25 dígitos são todos iguais
(`len(set(máscara)) == 1`, tipicamente "tudo 1"). O LaTeX descreve isso como
"máscaras idênticas entre documentos diferentes": é consequência, mas a
medida exata é "máscara com um só dígito repetido". Usar esta definição no
relatório.

Fração de documentos marcados como aplicáveis ou incertos (1 ou 2), em tarefas
que deveriam separar documentos:

| Tarefa | `mask` | `ids` | `named` |
|---|---:|---:|---:|
| `timeline` | 0,91 | 0,26 | 0,42 |
| `taxonomy` | 0,90 | 0,26 | 0,45 |
| `multiple_choice_exact` | 0,90 | 0,24 | 0,14 |
| `causal_multiple_choice` | 0,90 | 0,52 | 0,27 |
| `brazilian_cultural_choice` | 0,90 | 0,44 | 0,25 |
| `sentiment_exact` | 0,90 | 0,67 | 0,14 |
| `intent_classification` | 0,90 | 0,36 | 0,08 |

Leitura: no `mask` quase todas as tarefas ficam em 0,90, sinal de que o modelo
perde a posição de cada tarefa numa sequência de 25 dígitos e repete um padrão
em vez de ler o texto. Escrever o número (`ids`) melhora; deixar a gramática
escrever o nome (`named`) praticamente elimina o problema, ao custo de ~44%
menos documentos por segundo que o `mask` neste teste. Daí o comentário no
código: "Small models lose track of positions in a bare 25-digit mask."

## 4. O piloto: formato × modelo

Os seis pares Qwen (8B e 4B FP8 × três formatos) entraram no piloto oficial
(benchmark de 10 mil documentos, quatro réplicas TP=1 nas quatro RTX 4000 Ada),
mais o Muse Glimmer 30B FP8 só em `named` (uma réplica TP=4). Referência:
`gpt-6.2-astra` (esforço alto) em 410 documentos; números abaixo no split de
teste (205 documentos), taxonomia v1.

| Candidato | Docs/s | Vai à revisão | Dias estimados² | P cons. | R cons. | R sem revisão | P bruta | Passou |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| Qwen3-8B / named | 12,50 | 0,4% | 5,7 | 0,954 | 0,780 | 0,779 | 0,954 | não |
| Qwen3-8B / ids | 16,57 | 8,8% | 6,6 | 0,916 | 0,779 | 0,775 | 0,916 | não |
| Qwen3-8B / mask | 19,87 | 0,4% | 3,7 | 0,893 | 0,931 | 0,931 | 0,893 | não |
| Qwen3-4B / named | 17,91 | **99,8%** | 30,8 | 0,942 | 0,709 | **0,478** | 0,981 | não |
| Qwen3-4B / ids | 22,82 | 23,2% | 9,3 | 0,894 | 0,953 | 0,926 | 0,894 | não |
| Qwen3-4B / mask | 30,04 | 1,7% | 2,8 | 0,886 | 0,968 | 0,964 | 0,886 | não |
| **Muse 30B / named** | 1,89 | 1,2% | 36,6 | **0,956** | **0,909** | 0,909 | 0,956 | **sim** |
| Gemma 4 31B sozinho (named) | — | — | — | 0,955 | 0,694 | — | 0,995 | não |

² Corpus inteiro (5,9 M), incluindo a revisão pelo Gemma; antes da decisão de
selecionar o pool de 600 mil.

Leituras para o relatório:

- **Recall alto do `mask` não é mérito.** A referência marca em média 22,1 das
  25 tarefas e 16 tarefas são quase universais; um formato que marca quase tudo
  ganha recall de graça. O teste de 27/11 mostra que é isso que o `mask` faz.
- **`named` é o formato que lê**, mas no Qwen o recall fica baixo (0,78 no 8B)
  com precisão alta: indica um Qwen mais rigoroso que a referência.
- **Qwen3-4B em `named` manda quase todo documento à revisão**: põe algum `2` em
  99,8% dos documentos; sem a revisão o recall cai para 0,48. Isso explica os
  30,8 dias estimados apesar da primeira passagem rápida.
- **`ids` gera mais incertezas** (8,8% e 23,2% dos documentos vão à revisão);
  hipótese não verificada: a lista `u` explícita convida o modelo a usá-la.
- **Só o Muse em `named` passou** as três metas. Ele não foi testado em `mask`
  nem em `ids`.

## 5. Métricas e meta

Meta do piloto: precisão macro conservadora ≥ 0,90, recall macro conservador
≥ 0,85 e cobertura ≥ 0,95 no teste (`auto_evaluation.py`). Por tarefa, sobre os
documentos do teste:

- Células em que a referência diz `2` (incerta) não contam como acerto: se o
  modelo disse `1`, entram como falso positivo na **precisão conservadora**
  `TP / (TP + FP + incertas_marcadas_1)`; se disse outra coisa, entram como
  falso negativo no **recall conservador** `TP / (TP + FN + incertas_não_1)`.
- **Precisão/recall brutos** usam só as células em que a referência decidiu.
- **Cobertura** = fração de células em que a referência decidiu (0/1).
- As médias são macro (média simples das 25 tarefas); uma tarefa presente na
  referência que o modelo nunca marca entra com precisão 0, em vez de sumir da média.
- A predição avaliada é a máscara **depois** da revisão; o que continuou `2`
  conta como "não marcou".

## 6. O que foi usado em produção

- **Rotulagem publicada** (train e reserve do `cutia-sft-base-pool-v1`, taxonomia
  v2): Muse Glimmer FP8 em `named` como principal; Gemma 4 31B QAT em `named` como
  revisor das posições `2`. Ver
  [relatorio-classificador-dataset.md](relatorio-classificador-dataset.md).
- Os formatos `mask` e `ids` continuam no código (perfis do piloto, backend
  falso dos testes), sem uso em produção.
- O exemplo de resposta e o trecho real do prompt estão no LaTeX (figura
  `fig:prompt`); o prompt completo é gerado por `system_prompt("named")` em
  `prompts.py`.

## 7. Ressalvas

- O teste de formatos usou um modelo (Qwen3-8B), uma GPU e 118 documentos, na
  taxonomia v1; a versão `named` do teste não tinha a frase final "Decida cada
  linha pelo critério daquela tarefa.", acrescentada depois.
- A métrica do teste é um sintoma (saída degenerada), não acerto. A evidência de
  acerto é o piloto, contra uma referência automática e permissiva, sem
  anotação humana.
- O efeito do formato pode depender do tamanho do modelo: modelos maiores talvez
  mantenham a posição no `mask`. Não foi testado (o Muse só rodou em `named`).
- Os números do piloto são da taxonomia v1; a v2 (usada na publicação) teve só
  um teste de funcionamento em 47 documentos.
