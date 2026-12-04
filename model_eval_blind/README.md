# Avaliação cega dos modelos geradores

Esta pasta reúne os dados e o código auxiliar da avaliação cega do
[cutia-sft-generator-blind-eval-v1](https://huggingface.co/datasets/br-llm-data/cutia-sft-generator-blind-eval-v1),
separados do pacote `corpus2instruct` e da geração principal.

O download autenticado foi validado com **50 itens, 350 respostas e 25 tarefas**.
Cada item contém um documento, uma tarefa e sete respostas identificadas por
**A–G**. As letras são sorteadas novamente em cada item: a resposta A de dois
itens diferentes pode pertencer a modelos diferentes.

## Preparar os dados

Use Python 3.11+ e instale as dependências listadas em `requirements.txt`.
A partir da raiz do repositório, com a `.venv` existente:

```bash
.venv/bin/python -m pip install -r model_eval_blind/requirements.txt
.venv/bin/python model_eval_blind/download_dataset.py
```

O script usa `HF_TOKEN` do ambiente; quando essa variável não estiver definida,
lê `HF_TOKEN` da `.env` na raiz do projeto. A credencial deve ter acesso de
leitura aprovado ao dataset. O token não é incluído nos arquivos gerados.

Os caminhos padrão da `.env` e dos dados são resolvidos pela localização do
script. Assim, ele também pode ser executado a partir de outro diretório,
usando o caminho absoluto do interpretador e do script.

O resultado padrão é:

```text
model_eval_blind/data/
├── blind/
│   ├── para_juiz.jsonl
│   └── amostra_cega.csv
└── manifest.json
```

- `para_juiz.jsonl`: 50 objetos com `item`, `tarefa`, `documento` e `saidas`.
  Cada saída A–G contém `instrucao`, `entrada` e `saida`.
- `amostra_cega.csv`: 350 linhas, uma por resposta, com os campos de avaliação
  `fidelidade`, `correcao`, `formato`, `nota_total` e `comentario` vazios.
- `manifest.json`: revisão exata do dataset, data do download em UTC,
  contagens, esquema dos arquivos, tamanho em bytes e hash SHA-256 de cada
  arquivo baixado.

O script verifica a correspondência entre JSONL e CSV, identificadores únicos,
as sete respostas por item e os campos esperados. O download desta pasta ainda
não executa a avaliação nem preenche notas.

**Copie o CSV para outro arquivo antes de preencher as notas.** Uma nova
execução do download pode sobrescrever a cópia original. A pasta `data/` é
ignorada pelo Git, incluindo dados, notas e eventual chave dos modelos.

## Opções do download

```bash
.venv/bin/python model_eval_blind/download_dataset.py --help
```

| Opção | Comportamento |
|---|---|
| `--env-file CAMINHO` | Usa outra `.env`; `HF_TOKEN` do ambiente continua tendo prioridade. |
| `--output-dir CAMINHO` | Altera a pasta de saída; o padrão é `model_eval_blind/data/`. |
| `--revision REVISAO` | Seleciona branch, tag ou commit; o padrão é `main`. |
| `--include-key` | Baixa também a chave das identidades, em uma pasta separada. |

Todos os arquivos de uma execução são baixados do mesmo commit, registrado no
manifesto. Para repetir uma coleta, passe esse commit em `--revision`.
Se escolher uma saída fora de `data/`, configure o Git para ignorar esse novo
local também.

## Preservar a avaliação cega

Por padrão, a chave das identidades não é baixada. O material entregue ao juiz
deve conter somente os dados cegos, sem nomes de modelos ou a chave.

Quando for necessário revelar as identidades após a avaliação:

```bash
.venv/bin/python model_eval_blind/download_dataset.py --include-key
```

A chave fica em `data/private/chave/chave_modelos.csv`, separada de
`data/blind/`, e não deve ser enviada ao juiz. O manifesto informa se a chave
foi baixada nesta execução e se já existe localmente. Executar novamente sem
`--include-key` não remove uma chave baixada anteriormente.

## Pipeline com GPT-6.2 Sol

O único juiz é `gpt-6.2-sol`, via Responses API online. A pipeline não importa
o pacote principal. Use a `.venv` existente e instale as dependências desta
pasta antes de executar a CLI:

```bash
.venv/bin/python -m pip install -r model_eval_blind/requirements.txt
.venv/bin/python -m model_eval_blind --help
```

`OPENAI_API_KEY` do ambiente tem prioridade sobre a `.env` da raiz. O token
não é escrito em logs, eventos ou relatórios. Os caminhos padrão são
independentes do diretório atual; para chamar `python -m model_eval_blind`,
o repositório precisa estar no caminho de importação do Python.

### Contratos: originais ou reconstruídos e verificados

Os dois arquivos cegos não contêm variante nem contrato original. A chave
identifica o autor e os IDs de origem; ela não é um gabarito factual. Não use
o catálogo atual como substituto dos contratos que os geradores receberam.
Há dois caminhos, que não se misturam numa mesma preparação.

#### Replay verificado (usado na execução `sol-v1`)

As bases `run.db` dos braços do laboratório ficaram na máquina DGX e não
estão no backup do cluster. O comando abaixo reconstrói os contratos pelo
replay determinístico do plano, com o código histórico fixado:

```bash
.venv/bin/python -m model_eval_blind replay-provenance
.venv/bin/python -m model_eval_blind prepare
```

| Elemento fixado | Valor |
|---|---|
| Gerador | `sft_dataset_creator` no commit `7f19f1b7ee65…` (árvore do pacote `3b13161f…`), estilo `direct` |
| Pool | `br-llm-data/cutia-sft-base-pool-v1@e89dfcb0…`, `data/train-00000-of-00006.parquet` (50.000 linhas, SHA-256 do LFS conferido) |
| Seleção | `random.Random(20261201)` embaralha as 50.000 linhas; usam-se as 200 primeiras |
| Plano | `assigned-v1` com `VariantScheduler(42)`: 3.921 pares |

O código é exportado com `git archive` deste repositório (o commit precisa
existir localmente) para `data/private/replay/` e executado num subprocesso
`python -I`, sem importar o pacote atual. O shard é baixado com `HF_TOKEN`.
Cada uma das 50 vagas da amostra precisa coincidir em documento, tarefa e
dificuldade com a chave; qualquer divergência interrompe o comando. O resultado
fica em `data/private/provenance.jsonl` e `data/private/replay_manifest.json`.

O replay recupera variante, instruções da tarefa, formato e contrato derivado,
mas não os payloads dos geradores. Por isso, a igualdade com
`rendered_example` não é verificável; no lugar dela, a preparação executa
checagens objetivas do contrato (rótulos, alternativas, limites de palavras e
frases, formato de extração). O que não pode ser verificado sem o payload,
como gabarito de alternativas e cálculos, fica `nao_verificavel`. Requer
`pyarrow`, `pydantic` e `psutil`, já listados em `requirements.txt`.

#### Contratos originais de `run.db`

Se você tiver as bases `run.db` originais, crie um índice JSON privado no
formato abaixo. Caminhos relativos são resolvidos em relação ao índice:

```json
{"runs": [{"braco": "identificador_do_braco", "database": "run.db", "revision": "revisao_ou_snapshot_original"}]}
```

Inclua uma entrada para cada braço e execute:

```bash
.venv/bin/python -m model_eval_blind import-provenance --runs-index /caminho/runs-index.json
.venv/bin/python -m model_eval_blind prepare
```

O importador abre SQLite em modo somente leitura e exige que as mensagens e
os payloads originais tenham sido persistidos. Ele não reconstrói instruções
a partir da versão atual do gerador. Sem cobertura completa e correspondência
exata, não substitui um sidecar existente.

A preparação exige um JSONL exportado dos registros originais, uma linha por
candidato, com estes campos:

| Campo | Conteúdo |
|---|---|
| `braco`, `candidate_id` | Chave composta do registro original. |
| `document_id` | Documento de origem, conferido com a chave. |
| `task`, `difficulty` | Tarefa e dificuldade originais. |
| `variant` | Objeto dos parâmetros atribuídos; `{}` para variante padrão. |
| `task_instructions` | Instruções da tarefa efetivamente recebidas. |
| `response_format` | Formato final exigido pelo contrato original. |
| `task_contract` | Metadados técnicos originais: valores permitidos, permutação, operação etc. |
| `original_payload` | Objeto original retornado pelo gerador. |
| `rendered_example` | Objeto com `instrucao`, `entrada`, `saida`, idêntico ao exemplo arquivado. |
| `provenance_revision` | Revisão ou identificação imutável da fonte original. |

Os IDs de candidato se repetem entre braços. O importador confere a chave
composta, o documento, a tarefa, a dificuldade e o conteúdo exato; uma
coincidência de `candidate_id` sozinha é insuficiente. A preparação baixa a
chave privada na mesma revisão dos dados, mantendo-a fora das entradas do juiz.

```bash
.venv/bin/python -m model_eval_blind prepare --provenance /caminho/provenance.jsonl
.venv/bin/python -m model_eval_blind sample
```

Se faltar a proveniência, `prepare` termina com código 2 antes de chamar a
OpenAI. Entradas preparadas são invalidadas quando os arquivos de origem,
a chave ou a proveniência mudam.

### Referência cega e calibração

`sample` gera `data/reference/annotation_packet.jsonl` e `reference.jsonl`:
50 saídas, uma por item, duas por tarefa e sete ou oito por gerador. Dez
saídas de documentos não repetidos formam o desenvolvimento; as outras 40
formam a validação. Não há documento compartilhado entre os grupos.
`--annotator` registra quem anota (padrão `claude-opus-5-5`); na execução
`sol-v1`, Claude Opus 5.5 assumiu a anotação inicialmente prevista para o Codex.

O anotador preenche `result` nas 50 linhas sem consultar a chave ou notas
do juiz, e sem alterar os demais campos (o layout tem hash conferido). Cada
resultado possui as chaves `fidelidade`, `cumprimento`, `autocontencao`,
`correcao`, `portugues`, cada uma com `justificativa` antes de `nota` (inteiro
de 1 a 5), e `veredito` igual a `aceitavel` ou `inaceitavel`. A referência é
produzida por IA; não é validação humana independente.

A calibração tem duas etapas, sempre com três repetições por saída:

```bash
.venv/bin/python -m model_eval_blind pilot --split development --budget-usd 15   # 30 chamadas
.venv/bin/python -m model_eval_blind pilot --budget-usd 15                       # validação, 120 chamadas
.venv/bin/python -m model_eval_blind run --budget-usd 65 --concurrency 8         # 1.050 chamadas
.venv/bin/python -m model_eval_blind report
```

O desenvolvimento serve para encontrar problemas técnicos da rubrica; fica em
`runs/sol-v1/development/<hash da rubrica>/` e nunca aprova a calibração. Uma
rubrica alterada gera um novo diretório de desenvolvimento. A validação congela
a referência e a rubrica antes de enviar as chamadas, grava
`runs/sol-v1/calibration.json` e usa somente as 40 saídas de validação:
Spearman ≥0,70, mediana do kappa quadrático ≥0,60 e MAE ≤0,75. Métrica
indefinida ou ausência de variância bloqueia a produção. Depois de consultar a
validação, mudar a rubrica exige uma nova validação independente.

O orçamento de `pilot` cobre desenvolvimento e validação juntos: cada chamada
de `pilot` desconta o que a outra etapa já gastou. O orçamento de `run` é o
teto total, descontando o custo e a responsabilidade estimada de toda a
calibração. Os valores dos comandos são os limites aprovados para `sol-v1`,
não previsões de cobrança. A calibração precisa estar completa e aprovada
antes da produção.

### Execução, resultados e custos

O juiz recebe apenas um candidato por chamada. A ordem muda entre as três
repetições, com semente registrada. As chamadas não compartilham histórico;
usam raciocínio `medium`, saída estruturada, até 8.192 tokens totais de saída
e cache desativado. `temperature` não é enviada.

As notas finais são as medianas por critério, seguidas da média dos cinco
critérios com pesos iguais. A aceitabilidade exige todos ≥3, fidelidade e
correção ≥4, média ≥3,6 e nenhuma reprovação objetiva. A média de cada gerador
usa seus 50 itens; o IC95% usa 10.000 reamostragens pareadas por documento.
Há 46 documentos distintos. Resultados por tarefa, com apenas dois itens,
são descritivos.

A seleção upstream usa apenas a interseção dos pares aceitos pelos sete
geradores, com aceite de formato. Esse recorte não estima taxas globais de
rejeição ou inaplicabilidade. Os relatórios também mostram a variabilidade
das notas entre as três repetições.

`data/runs/sol-v1/` preserva configuração, hashes, eventos, uso e custos.
Uma execução é retomada com o mesmo comando; resultados válidos já concluídos
não são reenviados. Falhas não recebem nota zero. Reservas persistidas de
chamadas sem resposta confirmada entram como responsabilidade estimada.
O SDK não faz retries ocultos; o executor limita tentativas de transporte.

Preços Standard verificados em 04/12/2026: US$2/MTok de entrada e
US$10/MTok de saída. Com 4.000 tokens de entrada por chamada e saída total de
1.600 a 3.600 tokens, o primeiro ciclo de calibração custa US$3,60–6,60 e a
produção US$25,20–46,20: **US$28,80–52,80**, antes de tentativas extras e
recalibração. O raciocínio interno já integra os tokens de saída cobrados.
O cenário ampliado não é um teto. Fontes: [preços](https://developers.openai.com/api/docs/pricing)
e [raciocínio](https://developers.openai.com/api/docs/guides/reasoning).

Os dois entregáveis ficam em `reports/`, ignorados pelo Git:

- `relatorio_avaliacao.md`: implementação, cobertura, calibração, limitações,
  custos conhecidos e responsabilidades estimadas.
- `resultados_modelos.md`: tabela por gerador, critérios, média, IC95%,
  aceitabilidade, falhas e recortes por tarefa/dificuldade.

Sem contratos, calibração aprovada ou produção completa, `report` gera
diagnósticos explícitos sem notas e sem ranking. As identidades só são
associadas aos resultados depois que as notas completas estão congeladas.

O relatório também traz o histórico da rubrica (`RUBRIC_HISTORY` em
`judge.py`), as métricas de cada versão testada no desenvolvimento, o custo
por etapa e o custo médio observado por chamada. Desvios do plano próprios de
uma execução ficam em `data/runs/<execução>/disclosures.json`, no formato
`{"disclosures": ["..."]}`, e são citados literalmente.

### Verificação offline

```bash
.venv/bin/python -m pytest model_eval_blind/tests -q
```

Os testes usam dados sintéticos e transporte simulado; não consomem a API.
