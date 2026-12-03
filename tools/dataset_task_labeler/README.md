# dataset-task-labeler

Extra independente do Corpus2Instruct. Rotula cada linha de `train` de um
dataset do Hugging Face com as tarefas de SFT que o documento comporta e publica
o resultado como uma nova coluna, `sft_applicable_tasks`, em uma revisão do
mesmo repositório.

- `train`: lista ordenada (ordem canônica das 25 tarefas), sem duplicatas.
  `[]` significa que a avaliação terminou sem tarefas aplicáveis.
- Demais splits: `null`.
- Colunas originais, ordem das linhas, splits e row groups não mudam.

O perfil `carolina-wikipedia26tf-high` fixa o dataset
`br-llm-data/Carolina_Wikipedia26TF_HIGH@795a07d1dbe6c80ce91000aef59577b878aff2aa`
(5.908.040 linhas de `train`, 310.784 de `validation`) e as revisões dos modelos.

O perfil `cutia-sft-base-pool-v1` fixa o pool publicado em
`br-llm-data/cutia-sft-base-pool-v1@c493037939378c2f232b344e1c6b510f44b84aa1`:
300.000 linhas de `train` para rotular e 300.000 de `reserve` preservadas com
`null`. Usa [Muse Glimmer 30B da Meta](https://huggingface.co/meta-models/Muse-Glimmer-30B)
em BF16, TP=4, e Gemma 2×TP=2. O
[guia de execução e acompanhamento](../../docs/rotulagem-muse.md) traz os
comandos completos e a ressalva sobre a avaliação de qualidade da taxonomia v2.

Para esse pool, use um novo diretório de execução, sem `--pool`:

```bash
.venv/bin/dataset-task-labeler doctor --profile cutia-sft-base-pool-v1 \
  --work-dir runs/cutia-sft-base-pool-v1-labels-v2-meta
.venv/bin/dataset-task-labeler run \
  --work-dir runs/cutia-sft-base-pool-v1-labels-v2-meta --skip-quality-gate
```

O diretório `runs/cutia-sft-base-pool-v1-labels-v2` contém a execução concluída
e publicada com o checkpoint FP8 da RedHat e deve ser preservado. Um
`labeler.json` existente mantém o modelo gravado, mesmo com `--profile`;
o novo diretório recebe o checkpoint Meta.

O segundo comando dispensa explicitamente a aprovação atual: o piloto anterior
avaliou o checkpoint RedHat FP8 em `task-labels-v1`, não a configuração Meta
com v2. A exportação não apresenta essa execução
como aprovada. O perfil publica os rótulos no próprio pool, com tag
`task-labels-v2` e branch `task-labels-v2-staging`.

## Como funciona

1. **Primeira passagem:** `Qwen/Qwen3-8B-FP8`, uma réplica por GPU (TP=1), vLLM
   0.20 com batching contínuo e cache de prefixo. As 25 rubricas ficam em ordem
   fixa antes do documento, então o prefixo é idêntico em tokens para todas as
   linhas. Raciocínio desativado e saída restrita a `^[012]{25}$`
   (0 = inaplicável, 1 = aplicável, 2 = incerta), com `max_tokens=32`. A máscara
   vira nomes no código.
2. **Revisão e contexto longo:** `google/gemma-4-31B-it-qat-w4a16-ct` (TP=4)
   decide as posições marcadas com 2 e avalia os documentos que não cabem em
   `max_model_len` da primeira passagem. O que continua incerto fica fora da
   lista e vai para a tabela `audit`. Documentos maiores que a janela do revisor
   (262.144 tokens) são avaliados pelo trecho inicial que cabe, como faz o
   gerador (`context_truncated=true`), e ficam marcados como `truncated`.
3. Entradas idênticas do classificador (título + texto) são avaliadas uma vez.
   Cada reformulação é avaliada pelo próprio texto.

A taxonomia (critérios de aplicabilidade das 25 tarefas) está em
[`dataset_task_labeler/taxonomy.py`](dataset_task_labeler/taxonomy.py) e o prompt
em [`dataset_task_labeler/prompts.py`](dataset_task_labeler/prompts.py). A versão
atual, `task-labels-v2`, segue o catálogo ativo do gerador
(`corpus2instruct.assigned.catalog.ACTIVE_TASKS`): `short_answer` passou a ser
variante de `closed_qa`, `structured_extraction` de `information_extraction`, e
entraram `numerical_reasoning` e `procedural_qa`. Os outros 21 critérios são os
da `task-labels-v1`. A aprovação do Muse foi medida com RedHat FP8 na
`task-labels-v1`; ela não aprova a configuração Meta com v2, cujos comandos
acima usam `--skip-quality-gate`.

## Instalação

Da raiz do projeto:

```bash
.venv/bin/python -m pip install -e 'tools/dataset_task_labeler[gpu]'
```

Os modelos ficam em `.cache/sft-dataset-creator/models`, o mesmo cache do
projeto principal (nome histórico mantido); o Gemma já baixado é reaproveitado. As réplicas rodam com
`HF_HUB_OFFLINE=1`, então uma queda de rede não impede o reinício de uma réplica.

`dataset-task-labeler doctor --work-dir runs/carolina-task-labels-v1` confere
GPUs, vLLM, modelos em cache, disco e tmux.

## Fluxo

### 1. Piloto

```bash
.venv/bin/dataset-task-labeler pilot \
  --profile carolina-wikipedia26tf-high \
  --work-dir runs/carolina-task-labels-v1
```

O piloto baixa e confere o sha256 de cada Parquet, indexa as linhas e executa as
fases abaixo. Cada fase grava `pilot/phases/<fase>.json`; repetir o comando
continua da fase pendente (`--redo <fase>` refaz uma fase).

| Fase | O que faz |
|---|---|
| `samples` | Sorteia 256 linhas de aquecimento, 10.000 de benchmark e a amostra de anotação: 400 documentos, igualmente divididos entre as três origens (`__source__`) e quatro faixas de comprimento (≤512, ≤1.024, ≤2.048 e >2.048 tokens). |
| `sweep` | Testa `max_num_seqs` 16/32/64 × `max_num_batched_tokens` 8K/16K/32K para cada modelo Qwen, uma configuração por GPU em paralelo. |
| `candidates` | Benchmark das 10 mil linhas, após aquecimento, para Qwen3-8B e Qwen3-4B, máscara e JSON de IDs, com os parâmetros vencedores. Mede docs/s com leitura, tokenização, inferência e escrita, além de cache de prefixo, preempções e memória, utilização e potência por GPU. |
| `review` | Gemma TP=4 e 2×TP=2: vazão de revisão, vazão em documentos longos e rótulos de referência para a amostra. |
| `annotation` | Acrescenta documentos de tarefas raras, agrupa reformulações em famílias, separa calibração e teste por família e grava o pacote de anotação. |
| `report` | `pilot/report.md`: vazão, taxa de revisão, fila de contexto longo do corpus inteiro e prazo total estimado por candidato. |

### 2. Referência para avaliação

O piloto pode usar anotação humana adjudicada ou uma referência automática
independente dos modelos locais. Os arquivos e as decisões dos dois métodos
ficam separados; uma referência automática não é apresentada como anotação
humana.

#### 2.1. Alternativa automática pela API OpenAI

Instale também o extra de API:

```bash
.venv/bin/python -m pip install -e 'tools/dataset_task_labeler[api]'
```

O comando usa `OPENAI_API_KEY` do ambiente ou dos arquivos locais de ambiente,
sem gravar a chave nos artefatos. Ele envia somente os documentos da amostra de
anotação, não o corpus de 5,9 milhões de linhas. Na execução
`carolina-task-labels-v1`, a amostra contém 410 documentos.

```bash
# Primeira medição: anota até 5 documentos da amostra.
.venv/bin/dataset-task-labeler auto-annotate \
  --work-dir runs/carolina-task-labels-v1 \
  --model gpt-6.2-astra --reasoning-effort high \
  --budget-usd 100 --max-docs 5

# Retoma e completa a mesma referência, mantendo o teto cumulativo.
.venv/bin/dataset-task-labeler auto-annotate \
  --work-dir runs/carolina-task-labels-v1 \
  --model gpt-6.2-astra --reasoning-effort high \
  --budget-usd 100
```

A anotação é cega: o GPT recebe o documento e as 25 rubricas, sem previsões do
Qwen ou do Gemma. Para cada tarefa, retorna `0`, `1` ou `2`, uma justificativa
curta e evidências literais. Uma evidência que não aparece no documento mantém a
decisão incerta para auditoria; uma resposta recusada, incompleta ou inválida não
entra na referência concluída.

`pilot/auto_annotation/` contém o estado retomável, `reference.jsonl` com as
anotações e `manifest.json` com modelo, fingerprints, uso, custo estimado e
cobertura. O limite em `--budget-usd` é cumulativo entre retomadas e inclui
tentativas malsucedidas e reservas de requisições cujo custo ficou desconhecido.
Repetir o comando reaproveita os documentos concluídos. Trocar modelo, prompt,
taxonomia ou amostra exige uma nova referência, preservando a rastreabilidade.
As planilhas humanas não são preenchidas ou sobrescritas por esse comando.

#### 2.2. Anotação humana

O pacote fica em `runs/carolina-task-labels-v1/pilot/annotation/`:
`GUIDELINES.md`, `docs/<sample_id>.txt`, `annotator_A.csv` e `annotator_B.csv`.
Duas pessoas anotam de forma independente, com `0` ou `1` em cada uma das 25
colunas. Depois:

```bash
.venv/bin/dataset-task-labeler adjudicate --work-dir runs/carolina-task-labels-v1 \
  runs/carolina-task-labels-v1/pilot/annotation/annotator_A.csv \
  runs/carolina-task-labels-v1/pilot/annotation/annotator_B.csv
# preencha a coluna "final" de pilot/annotation/adjudication.csv e rode de novo:
.venv/bin/dataset-task-labeler adjudicate --work-dir runs/carolina-task-labels-v1 \
  runs/carolina-task-labels-v1/pilot/annotation/annotator_A.csv \
  runs/carolina-task-labels-v1/pilot/annotation/annotator_B.csv \
  --resolved runs/carolina-task-labels-v1/pilot/annotation/adjudication.csv
```

O primeiro comando mostra concordância e kappa por tarefa. O segundo grava
`pilot/annotation/gold.csv`.

### 3. Decisão

Para a referência automática completa:

```bash
.venv/bin/dataset-task-labeler pilot --work-dir runs/carolina-task-labels-v1 \
  --auto-reference runs/carolina-task-labels-v1/pilot/auto_annotation/reference.jsonl
```

A avaliação compara o pipeline completo (Qwen + revisão do Gemma) com o GPT,
preservando a divisão por famílias em calibração e teste. Ajustes de prompt devem
usar somente a calibração; a configuração deve estar congelada antes do teste.
São relatadas métricas por tarefa, suporte positivo, cobertura e abstenções. As
decisões `2` da referência não viram negativas: o controle usa limites
conservadores de precisão e recall, considerando os possíveis erros nessas
posições, e exige cobertura mínima geral e por tarefa.

A aprovação automática exige 90% de precisão macro e 85% de recall macro contra
essa referência, além dos controles de cobertura e integridade. Essas métricas
medem **concordância automática**, sem comprovar qualidade perante pessoas. A
decisão fica em `pilot/automatic_decision.json`, com
`validation_kind="automatic"` e `human_validated=false`. O manifesto exportado e o
card do dataset preservam essa informação. Uma decisão antiga ou com evidências
alteradas não aprova a configuração atual.

Para a anotação humana adjudicada:

```bash
.venv/bin/dataset-task-labeler pilot --work-dir runs/carolina-task-labels-v1 \
  --gold runs/carolina-task-labels-v1/pilot/annotation/gold.csv
```

Para cada candidato, a avaliação simula o pipeline publicado (primeira passagem
+ revisão do Gemma nas posições incertas) e mede, no teste, precisão e recall
por tarefa, macro, NPV e as listas vazias. Escolhe a configuração com **menor
tempo total estimado** que alcance **90% de precisão macro e 85% de recall
macro**. Tarefas raras e textos longos são conferidos à parte e aparecem como
alertas. A escolha é gravada em `labeler.json`. `run` recusa iniciar sem essa
aprovação humana ou automática válida (`--skip-quality-gate` existe para testes
conscientes).

### 4. Onda de 100 mil linhas e execução completa

```bash
.venv/bin/dataset-task-labeler run --work-dir runs/carolina-task-labels-v1 --max-rows 100000

tmux new -s sft-labels \
  '.venv/bin/dataset-task-labeler run --work-dir runs/carolina-task-labels-v1'
```

Para acompanhar em outra sessão SSH, ou reconectar:

```bash
.venv/bin/dataset-task-labeler status --work-dir runs/carolina-task-labels-v1 --watch
tmux attach -t sft-labels
```

A barra mostra a etapa, linhas finalizadas, docs/s, ETA, casos em revisão e
falhas. `status --watch` lê o mesmo progresso do SQLite em modo somente leitura
e mostra também docs/s, uso de KV e acerto do cache de prefixo por réplica.

### 4b. Alternativa: rotular só um pool diverso de documentos base

Para gerar um número fixo de instruções (por exemplo 4,2 milhões, cerca de 217
mil documentos com o rótulo atual), não é preciso rotular o `train` inteiro. O
`select` escolhe um pool ordenado que evita repetir o mesmo assunto e equilibra
formatos e temas:

```bash
.venv/bin/dataset-task-labeler select --work-dir runs/carolina-task-labels-v1
```

| Fase | O que faz | Artefato em `selection/` |
|---|---|---|
| `catalog` | fonte, estilo de reescrita, gênero e URL de proveniência (cabeçalho TEI da Carolina), tamanho e hash do texto de cada entrada | `catalog.parquet` |
| `upstream` | liga cada reescrita da Wikipedia ao artigo de origem, pelo hash do texto em `br-llm-data/wikipedia_rephrase_pt` (revisão fixada; o `id` lá é o do artigo, comum aos 9 estilos) | `upstream_links.parquet` |
| `families` | agrupa as versões de cada artigo; estima quanto uma amostra aleatória repetiria | `families.parquet` |
| `embed` | `Qwen3-Embedding-0.6B` nos 512 tokens iniciais de um representante por família, uma réplica por GPU | `embeddings/` |
| `topics` | k-means esférico (4.096 temas) e união de quase duplicatas dentro de cada tema, com similaridade de cosseno ≥ 0,92 (`--threshold`). Nesse limiar, 70% das páginas da pt.wikipedia.org dentro da Carolina se unem à sua cópia na parte Wikipedia (mediana 0,973), contra 0,35% dos pares de artigos distintos. Reescritas do mesmo artigo não servem de calibração: uma versão em tabela ou em matemática fica tão longe quanto um artigo diferente do mesmo assunto, e elas já estão ligadas de forma exata pela origem | `topics.parquet` |
| `pool` | uma versão por unidade, cotas por tema proporcionais à raiz do tamanho, formatos equilibrados, ordem intercalada (todo prefixo é balanceado) | `pool.parquet` |

A fase `dataset` materializa o pool como dataset: as linhas de origem inteiras,
na ordem do pool, com `pool_rank`, `topic_id`, `format`, `article_id`,
`source_file` e `source_row`, em `selection/dataset/` (splits `train`, os que
serão rotulados, e `reserve`, a continuação), com card e manifesto. Para
publicar (cria privado, envia, confere tamanho e sha256, liga o gated e só então
torna visível):

```bash
.venv/bin/dataset-task-labeler publish-pool --work-dir runs/carolina-task-labels-v1 \
  --repo-id br-llm-data/cutia-sft-base-pool-v1 --gated manual
```

Depois, rotule só o pool (ou um prefixo dele):

```bash
.venv/bin/dataset-task-labeler run --work-dir runs/carolina-task-labels-v1 \
  --pool runs/carolina-task-labels-v1/selection/pool.parquet --pool-size 300000
```

O alcance fica gravado no `run.db`: execuções seguintes e `export` o usam. Ele
pode crescer ao longo do mesmo pool (`--pool-size` maior), mas não trocar de
pool nem encolher. O pool é processado em ondas na ordem do pool, então uma
execução interrompida deixa um prefixo rotulado. Na exportação, as linhas de
`train` fora do pool ficam `null` (não avaliadas), e o card e o manifest
registram o pool.

Esse comando com `--pool` continua exportando e publicando no repositório de
origem configurado no diretório de execução. Para acrescentar rótulos ao
`cutia-sft-base-pool-v1` já publicado, use o perfil e o novo diretório descritos
no início deste documento: o próprio `train` já é o escopo selecionado.

**Muse Glimmer.** O candidato `muse-glimmer-30b/named` usa
`meta-models/Muse-Glimmer-30B@1297fd7dfeac4598948a5d15886968435c81c2b7`,
em BF16, sem quantização, como uma réplica TP=4. Usa vLLM 0.28;
suas réplicas rodam com o interpretador de `.venv-muse-glimmer` (campo
`python` do engine), enquanto o resto do pipeline segue no vLLM 0.20:

```bash
uv venv .venv-muse-glimmer --python 3.12
VIRTUAL_ENV=$PWD/.venv-muse-glimmer uv pip install "vllm==0.28.0" -e tools/dataset_task_labeler
```

O caminho do interpretador fica gravado em `labeler.json` e não entra na
identidade dos rótulos. Se o checkout mudar de pasta, ele é resolvido pelo mapa
local do checkout (`tools/checkout_paths.py`, veja o
[guia de migração](../../docs/migracao-corpus2instruct.md)), sem reescrever o arquivo.

### 5. Publicação

```bash
.venv/bin/dataset-task-labeler publish \
  --work-dir runs/carolina-task-labels-v1 \
  --tag task-labels-v1
```

O comando:

1. consolida os Parquets em `export/`, preservando row groups, e verifica, por
   row group, a igualdade de cada coluna original (floats comparados bit a bit,
   inclusive NaN), os digests por coluna, a cobertura de todas as linhas de
   `train`, a canonicidade das listas e o `null` dos outros splits;
2. cria a branch `task-labels-v1-staging` a partir da revisão base e envia
   `data/*.parquet`, `README.md` e `task_labels_manifest.json` com
   `upload_large_folder` (retomável);
3. reabre o commit remoto pelo SHA e confere o sha256 LFS e o tamanho de cada
   arquivo, os rodapés Parquet, o README e o manifest, e lê amostras dos dois
   splits com `datasets`;
4. só então cria a tag `task-labels-v1` nesse commit. `main` não muda.

O token vem da variável indicada em `publish.token_env` (no perfil:
`HF_ORG_TOKEN`, procurada no ambiente e depois só essa chave no `.env`), ou de
`--token-env`. O comando pede confirmação; `--yes` dispensa.

## Publicação independente de cada split

Quando `train` e `reserve` são rotulados em máquinas diferentes, use
`publish-split`, em vez de `publish`. A exportação local contém os dois splits,
mas a publicação por split envia somente os Parquets do split solicitado e o
manifesto `task_labels_manifests/<split>.json`. Os demais arquivos do Hub,
incluindo os rótulos produzidos pela outra máquina, são preservados.

Para publicar automaticamente assim que **todo** o split estiver concluído:

```bash
.venv/bin/dataset-task-labeler watch-publish \
  --work-dir runs/cutia-sft-base-pool-v1-labels-v2-meta \
  --split train --branch main \
  --repo-id br-llm-data/cutia-sft-base-pool-v1 \
  --repo-id costadev00/cutia-sft-base-pool-v1
```

Na máquina de `reserve`, use seu diretório e `--split reserve`, indicando os
mesmos destinos. Sem `--repo-id`, vale o repositório do dataset de origem;
sem `--branch`, vale `publish.staging_branch` do diretório.
O token de escrita vem de `publish.token_env`, procurado no ambiente e no
`.env`; no perfil CutIA, é `HF_ORG_TOKEN`.

O observador verifica o estado a cada 60 segundos, sem usar GPUs. Um teste
concluído com `--max-rows 1000` não libera a publicação: são exigidos o split
completo, os fingerprints atuais e ausência de erros e revisões pendentes.
Depois, adquire a trava da execução, exporta, confere os arquivos e cria um
commit condicionado ao SHA remoto mais recente. Se a outra máquina publicar
durante o envio, o publicador atualiza a referência e tenta novamente sem
sobrescrever o outro split. Repetir uma publicação idêntica não cria outro
commit. O espelho pessoal é conferido pelos hashes dos arquivos da origem,
sem exigir que os repositórios compartilhem o mesmo histórico Git. Não há
criação de tag nesse fluxo.

O acompanhamento fica em `<work-dir>/auto-publish.json`; após sucesso, o SHA e
a validação de cada destino ficam em
`<work-dir>/publications/<namespace>/<repo>/<split>.json`. O recibo
`<work-dir>/publish-split-<split>.json` também é gravado para o repositório de
origem. O observador só registra sucesso quando todos os destinos estiverem
validados; se o segundo falhar, preserva o recibo do primeiro. Uma retomada
confere o destino já publicado e não cria um commit duplicado.
Falhas de conexão, timeout, limitação de taxa ou indisponibilidade do Hub
geram novas tentativas a cada minuto. Erros de permissão ou de validação
encerram o observador com estado `error`, preservando os recibos concluídos.
Para publicar uma execução já completa sem esperar, use `publish-split` com os mesmos argumentos.
`watch-publish --once` verifica uma vez e também publica se já estiver completa.

O helper `tools/prepare_cutia_generation.py` aceita o recibo do `train` da
origem ou o `publish.json` integral. No fluxo por split, confere o manifesto
`task_labels_manifests/train.json` no SHA publicado e prepara a geração local
sem exigir uma publicação integral ou a rotulagem da `reserve`.

## Retomada e falhas

- O estado fica em `run.db` (SQLite WAL): linhas identificadas por arquivo e
  posição, entradas deduplicadas e resultados por fingerprint (revisão do
  dataset, modelo, prompt e taxonomia). Parâmetros de vazão (réplicas, lotes,
  memória) não entram no fingerprint e podem mudar entre execuções.
- Ctrl-C, SIGTERM ou SIGHUP param de forma limpa; um segundo sinal força a
  parada. Repetir o mesmo `run` no mesmo diretório retoma do checkpoint, sem
  refazer resultados gravados.
- Se uma réplica cai, o que ela já entregou é gravado, o restante volta à fila
  em blocos menores que rodam isolados e a réplica é reiniciada. Só o documento
  que derruba a réplica sozinho tem a tentativa contada. Após `max_attempts`, o
  erro técnico fica registrado.
- Erros técnicos têm estado próprio (`error`), aparecem como falhas no
  progresso e bloqueiam `export` e `publish`. `run --retry-errors` libera nova
  tentativa.
- Cada réplica lidera um grupo de processos. Ao parar ou reiniciar uma
  réplica, o grupo inteiro é encerrado (SIGTERM e depois SIGKILL), inclusive
  os workers de tensor parallel do vLLM que continuem vivos depois do líder.
- Cada réplica escreve numa fila de resultados própria. Uma réplica que morre
  no meio de uma escrita não bloqueia as outras; o que ela deixou completo na
  fila é lido com limite de tempo antes de a fila ser descartada.
- Réplicas com mais de uma GPU (Gemma, Muse) rodam com `NCCL_P2P_DISABLE=1` e
  `disable_custom_all_reduce=True` (campos `env` e `engine_args` do engine).
  Nesta máquina, com IOMMU ativo, o CUDA anuncia acesso P2P entre as GPUs, mas
  as transferências nunca chegam: com TP=2, o primeiro all-reduce do NCCL fica
  preso para sempre, com as GPUs a 100%. O TP=4 escolhia sozinho memória
  compartilhada e funcionava. Para conferir outra máquina, rode um all-reduce
  de duas GPUs com `NCCL_DEBUG=INFO` e veja se o canal sai `via P2P` e termina.

## Desenvolvimento

```bash
.venv/bin/python -m pip install -e 'tools/dataset_task_labeler[dev]'
cd tools/dataset_task_labeler && ../../.venv/bin/python -m pytest -q
```

Os testes usam um backend falso determinístico em processos reais. Ele cobre
execução completa, onda com `--max-rows`, interrupção e retomada, queda única
e queda persistente de réplica, saída inválida, documentos longos e truncados,
exportação sem linhas duplicadas, publicação com Hub simulado, piloto completo,
decisão pelo gold e CLI.
