# Separação do dataset base: seleção e agrupamento do pool CutIA

Dossiê técnico da etapa que transformou o corpus `Carolina_Wikipedia26TF_HIGH`
(5,9 milhões de linhas) no pool ordenado de 600 mil documentos
`br-llm-data/cutia-sft-base-pool-v1`, base da geração de instruções SFT.
Escrito em 03/12/2026 para (1) outro agente retomar o trabalho sem esta máquina
e (2) servir de fonte ao relatório final. Todos os números abaixo saem dos
artefatos da run `runs/carolina-task-labels-v1/selection/` (cópias em
[evidence/local/…/selection/](evidence/local/runs/carolina-task-labels-v1/selection/));
nada foi recalculado de memória.

- Rotulagem posterior (Muse + Gemma, 25 tarefas) e classificador: ver
  [relatorio-classificador-dataset.md](relatorio-classificador-dataset.md).
- Narrativa já escrita para o relatório: [report.tex](../report.tex), seções
  "A mudança de estratégia" e "Seleção por diversidade" (linhas ~559–870),
  figuras em [report_figures/](../report_figures/).
- Mapa interativo (UMAP + 16 grandes áreas): artifact
  <https://claude.ai/artifact/C9syy5t6iLCs88d1JR7mEB>.
- Scripts e dados auxiliares que só existiam em `/tmp`: [separacao-dataset-base/](separacao-dataset-base/).

## 1. Por que selecionar em vez de rotular tudo

O plano original era rotular as 5.908.040 linhas. O piloto (28/11) mostrou que o
único classificador aprovado, Muse Glimmer 30B FP8, faz 1,89 docs/s nas quatro
RTX 4000 Ada: cerca de 36 dias para o corpus inteiro. A pergunta mudou de
"quais tarefas cada documento comporta" para "quantos e quais documentos bastam".

- Meta: 4,2 milhões de instruções. O planejador gera um par por
  documento × tarefa aplicável.
- O Muse marca, em média, 20,5 tarefas por documento (1.000 docs sorteados) e o
  gerador aceitou 94,2% dos pares numa rodada recente:
  4,2 M / (20,5 × 0,942) ≈ **217 mil documentos**. Cenários: 205 mil (100% de
  aceite), 227 mil (90,2%), 267 mil (76,7%). Com a média observada depois no
  `train` rotulado (19,546 tarefas/doc), a mesma conta dá ~228 mil.
- Formato e gênero decidem quais tarefas se aplicam (Muse, 1.410 docs; margem de
  ~10 pontos nos grupos pequenos):

| Grupo | Sentimento | Intenção | Cultura brasileira | Causa e efeito |
|---|---:|---:|---:|---:|
| Carolina jornalístico | 84% | 70% | 72% | 91% |
| Reescrita `article_pt` | 91% | 83% | 24% | 79% |
| Reescrita `faq_pt` | 17% | 77% | 25% | 42% |
| Reescrita `math_pt` | 0% | 1% | 11% | 1% |
| Wikipedia original | 20% | 47% | 19% | 56% |

Conclusão de projeto: escolher os documentos é escolher a diversidade das
instruções. Uma amostra aleatória repetiria assuntos (as nove reescritas de um
artigo) e herdaria o desequilíbrio do corpus (81% reescritas).

## 2. Corpus de origem

`br-llm-data/Carolina_Wikipedia26TF_HIGH`, revisão
`795a07d1dbe6c80ce91000aef59577b878aff2aa`, split `train` (o `validation`,
310.784 linhas, ficou fora do pool).

| Fonte | Linhas | Entradas únicas | Caracteres | Observação |
|---|---:|---:|---:|---|
| `wikipedia_rephrase_pt` (reescritas) | 4.768.049 | 4.768.046 | 13,2 bi | 9 estilos, ~529,8 mil cada; sem título nem id do artigo |
| `carolina` | 622.425 | 622.411 | 2,37 bi | gêneros: Instructional 453.976, Journalistic 146.588, Virtual Forum 15.114, Academic 2.970, Pedagogical 1.864, outros < 1 mil |
| `wikipedia` (originais) | 517.566 | 517.566 | 2,69 bi | um artigo por linha, com título |
| **Total** | **5.908.040** | **5.908.023** | | entrada = título + texto deduplicado exatamente |

Estilos de reescrita: `article_pt`, `narrative_pt`, `table_pt`, `explanation_pt`,
`faq_pt`, `math_pt`, `commentary_pt`, `discussion_pt`, `tutorial_pt`.
Hosts da Carolina: 446.149 linhas vêm de `pt.wikipedia.org` (versão de outro
dump da Wikipedia, origem das quase duplicatas da seção 4.5), depois kaggle.com
109.549, jornal.usp.br 19.130, pt.wiktionary 13.537, pt.wikinews 13.385 e outros.

## 3. Visão geral do comando `select`

Implementado em `tools/dataset_task_labeler/dataset_task_labeler/selection/`,
exposto como `dataset-task-labeler select` (no checkout 0.4.0, mesma ferramenta
em `tools/dataset_task_labeler`). Sete fases retomáveis; cada uma grava um
Parquet e um JSON de resumo em `<work-dir>/selection/`.

```mermaid
flowchart LR
    A["catalog<br/>5.908.023 entradas"] --> B["upstream<br/>reescrita→artigo por SHA-256"]
    B --> C["families<br/>1.697.638 famílias"]
    C --> D["embed<br/>Qwen3-Embedding-0.6B, 512 tokens"]
    D --> E["topics<br/>k-means esférico k=4.096<br/>+ quase duplicatas τ=0,92<br/>→ 1.366.398 unidades"]
    E --> F["pool<br/>cotas √n, 1 versão/unidade,<br/>ordem intercalada → 600.000"]
    F --> G["dataset<br/>train 0–299.999 · reserve 300.000–599.999"]
```

| Fase | Código | Artefato | Criado (UTC, 28/11) |
|---|---|---|---|
| catalog | `catalog.py` | `catalog.parquet`, `catalog.json` | 16:39 |
| upstream | `upstream.py` | `upstream_links.parquet`, `upstream.json` | 17:00 |
| families | `grouping.py` | `families.parquet`, `families.json` | 17:00 |
| embed | `embed.py` | `embeddings/part-*.npy`, `representatives.parquet`, `embeddings.json` | 18:29 (resumo) |
| topics | `topics.py` | `topics.parquet`, `topics.json` | 18:33 |
| pool | `pool.py` | `pool.parquet`, `pool.json` | 18:34 |
| dataset | `materialize.py` | `dataset/data/*.parquet`, `pool_manifest.json`, `README.md` | 21:19 |

As fases topics/pool foram refeitas no dia com o limiar final; os horários são
os dos JSONs que valem.

## 4. Fase a fase

### 4.1 catalog — inventário

Lê cada shard do `train` na revisão fixa e grava, por entrada: `input_id`,
`shard_id`, linha, fonte, estilo, gênero, host, tamanho em caracteres e
`text_sha` (SHA-256 do texto bruto, truncado). As fases seguintes leem só o
catálogo, não os textos.

### 4.2 upstream — origem das reescritas

As reescritas do HIGH não trazem título nem id do artigo. O dataset de origem
`br-llm-data/wikipedia_rephrase_pt@b483a3205e6370a7e1d93b95faf06b342e23f223`
guarda cada reescrita sob o id do artigo (comum aos nove estilos), com o texto
idêntico byte a byte. Cada arquivo upstream é baixado e hasheado num processo
filho com limite de tempo (download travado é morto e retomado) e apagado em
seguida; os casamentos por arquivo são salvos (retomável).

- **4.768.046 de 4.768.046 reescritas ligadas (100%)**, em todos os estilos.
- 561.544 artigos no upstream; 4.178 entradas com várias cópias upstream;
  **12 entradas reclamadas por mais de um artigo**; **494 divergências de
  estilo** (estilo no HIGH ≠ estilo no upstream).

### 4.3 families — versões do mesmo artigo

Chave de família: `article:<id_upstream>` para reescritas ligadas;
`input:<input_id>` para todo o resto (originais da Wikipedia e Carolina viram
famílias unitárias). Originais **não** são ligados às reescritas por
identificador; só podem se juntar a elas na fase de quase duplicatas.

- **1.697.638 famílias**: 557.661 de artigos (reúnem as 4.768.046 reescritas),
  622.411 unitárias da Carolina, 517.566 unitárias de originais.
- Versões por artigo: 9 estilos em 351.253 famílias (63%), 8 em 166.693,
  7 em 34.827, 6 em 4.354; 93% têm ≥ 8 versões. 132 famílias repetem um estilo;
  116 famílias têm 10–16 versões (estilos repetidos no upstream).
- Fórmula do custo de não agrupar: numa amostra uniforme de fração `f`, uma
  família de `n` membros contribui `n·f − (1 − (1 − f)ⁿ)` repetições esperadas.
  Amostra de 217 mil: 22.555 repetições (10,4%); de 300 mil: 41.824 (13,9%).

### 4.4 embed — um vetor por família

- **Representante**: a única entrada da família, ou, para artigos, a reescrita
  mais próxima de prosa pela ordem `article_pt > explanation_pt > narrative_pt >
  tutorial_pt > faq_pt > commentary_pt > discussion_pt > table_pt > math_pt`.
- **Modelo**: `Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`,
  1.024 dimensões, pooling do último token, vetores normalizados (float16).
- **Janela**: primeiros **512 tokens** (o texto é cortado em 512 × 8 caracteres
  antes e o tokenizer trunca exatamente em 512).
- **Execução**: vLLM 0.20, `runner="pooling"`, uma réplica por GPU (4 GPUs),
  `gpu_memory_utilization=0,85`, blocos de 40 mil representantes (43 blocos)
  salvos ao terminar; retomada pelo último bloco completo; GPU sem progresso por
  30 min é parada. Cerca de **105 docs/s por GPU, 72 minutos no total**.
- **Bug contornado**: no vLLM 0.20 o pooling do último token para de devolver
  saídas quando o prompt é dividido entre passos do escalonador (chunked
  prefill). Solução: `enable_chunked_prefill=False`, sem prefix caching e
  orçamento de tokens que comporta prompts inteiros (`max_num_batched_tokens ≥
  32.768`, `max_num_seqs=256`).
- **Amostra de calibração**: 5.000 famílias de artigo com várias versões; para
  cada uma, embeda-se outra reescrita além do representante (pares sabidamente
  do mesmo artigo). Semente 20261128.

### 4.5 topics — o agrupamento (núcleo da etapa)

Duas operações em sequência sobre os 1.697.638 vetores
(`TopicSettings`, [topics.py](../tools/dataset_task_labeler/dataset_task_labeler/selection/topics.py)):

**(a) Temas: k-means esférico**

| Parâmetro | Valor |
|---|---|
| k (temas) | **4.096** |
| Iterações | 25 (número fixo, sem critério de convergência) |
| Inicialização | 4.096 vetores sorteados (`torch.randperm`, semente **20261128**) |
| Atribuição | maior produto interno com os centróides normalizados (= cosseno) |
| Atualização | centróide = soma dos membros (normalizada na iteração seguinte) |
| Grupo vazio | ressemeado com os pontos mais distantes do próprio centróide |
| Precisão / dispositivo | float16 em CUDA, lotes de 131.072 vetores |
| Saída | `cluster_id` e `centroid_similarity` por família |

Tamanho dos temas (representantes): p10 = 221, mediana = 387, p90 = 634,
máximo = 1.722. Os temas são os **estratos das cotas** do pool; não têm nome.
Não há registro de varredura de k: 4.096 é o valor padrão do código.

**(b) Quase duplicatas: unidades**

Dentro de cada tema, todos os pares de representantes com cosseno ≥ τ
(produto matricial em blocos de 8.192) são unidos por union-find; cada
componente conexo é uma **unidade** (um "assunto"), e o pool aceita no máximo
um documento por unidade. O alvo são cópias: páginas da Wikipedia que também
estão na Carolina (outro dump), stubs que diferem só por um nome.

Escolha do limiar τ, em duas tentativas:

1. **Calibração em pares de reescritas (descartada).** O limiar mais alto que
   ainda une 90% dos pares conhecidos (mesmo artigo, estilos diferentes) deu
   **τ = 0,593**. Ele uniu também **85,5% dos vizinhos que são artigos
   distintos**, e 1,7 milhão de famílias virou só ~135 mil unidades. Motivo: uma
   versão `math_pt` ou `table_pt` fica, no espaço de embeddings, tão longe do
   `article_pt` quanto um artigo diferente do mesmo assunto (pares conhecidos:
   p10/p50/p90 = 0,593/0,829/0,891; vizinhos distintos: 0,577/0,680/0,809).
   As reescritas já estão ligadas exatamente na fase upstream; esta fase é para
   cópias.
2. **Medição por tipo de par (adotada).** Para cada representante, o vizinho
   mais próximo de outra família no mesmo tema
   ([neighbour_similarity.json](evidence/local/runs/carolina-task-labels-v1/selection/neighbour_similarity.json),
   script [neighbour_similarity.py](separacao-dataset-base/scripts/neighbour_similarity.py)):

| Tipo de par | n | p10 | Mediana | p90 | p99 | ≥ 0,90 | **≥ 0,92** | ≥ 0,94 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Carolina de pt.wikipedia → Wikipedia | 446.144 | 0,660 | **0,973** | 0,994 | 1,000 | 72,6% | **70,1%** | 66,0% |
| Carolina de outras fontes → Wikipedia | 173.736 | 0,508 | 0,620 | 0,761 | 0,871 | 0,42% | **0,21%** | 0,11% |
| Original → família de reescritas mais próxima | 499.488 | 0,456 | 0,618 | 0,877 | 0,916 | 3,35% | **0,65%** | 0,05% |
| Original → outro original | 517.566 | 0,590 | 0,694 | 0,838 | 0,934 | 2,63% | **1,52%** | 0,83% |
| Reescrita → reescrita de outro artigo | 557.661 | 0,578 | 0,679 | 0,808 | 0,896 | 0,84% | **0,35%** | 0,12% |

Com **τ = 0,92**: 70% das cópias Carolina-de-Wikipedia são capturadas, contra
0,35% de pares de artigos distintos. Na amostra de calibração, τ = 0,92 une
1,1% dos pares de reescritas e 0,36% dos vizinhos distintos (esperado, pela
razão do item 1). Amostras sorteadas das uniões confirmaram o mesmo texto
(exemplo: "Julieta Kirkwood" na Wikipedia e na Carolina; script
[inspect_topics.py](separacao-dataset-base/scripts/inspect_topics.py)).

Resultado:

| Medida | Valor |
|---|---:|
| Pares ≥ 0,92 | 370.367 |
| Unidades | **1.366.398** |
| Famílias absorvidas | 331.240 |
| Unidades de tamanho 1 / 2 / 3 / 4 | 1.052.621 / 304.302 / 6.912 / 1.767 |
| Unidades com mais de 10 famílias | 185 |
| Tempo da fase (CUDA) | 11,1 s |

### 4.6 Grandes áreas e mapa (visualização, fora da ferramenta)

O mapa do artifact e a Figura `fig_map.png` vieram de um script avulso,
[embedding_map.py](separacao-dataset-base/scripts/embedding_map.py), executado
em 28/11 num ambiente separado com `umap-learn 0.6.0`. **As grandes áreas não
participam da seleção**: as cotas usam os 4.096 temas. Servem para descrever e
inspecionar o pool.

- **Centróides de tema**: soma (float64) de todos os vetores de cada tema,
  normalizada.
- **16 grandes áreas**: k-means esférico em NumPy sobre os 4.096 centróides,
  k = 16, 50 iterações, inicialização por sorteio (semente 20261128). Cada tema
  pertence a uma área; cada documento herda a área do seu tema.
- **Projeção**: amostra uniforme de **40.000 representantes** (semente
  20261128), UMAP com `n_neighbors=30`, `min_dist=0,12`, `metric="cosine"`,
  `random_state=20261128`, `low_memory=True`.
- **Rótulo de cada ponto**: título do original da Wikipedia ou os primeiros
  90 caracteres do texto.
- **Nomes das áreas**: escritos por Claude a partir de 25 títulos de originais
  sorteados por área ([macro_examples.json](separacao-dataset-base/dados/macro_examples.json)).
  São interpretações, não categorias do corpus.
- **"Assunto no pool"**: a unidade do ponto está entre as posições 0–299.999 do
  pool (o split `train`). Esperado: 300.000 / 1.366.398 ≈ 22%; medido: 22,0%.

Composição da amostra: Carolina 14.623 (36,6%), reescritas 13.110 (32,8%),
originais 12.267 (30,7%), igual à proporção dos representantes.

| # | Grande área | Temas | Pontos | Parte do mapa | Assunto no pool | Fontes (maior → menor) |
|---:|---|---:|---:|---:|---:|---|
| 2 | Lugares e geografia | 411 | 3.837 | 9,6% | 23% | reescrita 34 / original 33 / Carolina 33 |
| 8 | Biografias do mundo lusófono | 326 | 3.575 | 8,9% | 22% | reescrita 36 / original 33 / Carolina 31 |
| 6 | Política, eleições e sociedade | 298 | 3.013 | 7,5% | 19% | **Carolina 80** / reescrita 11 / original 9 |
| 15 | Biografias internacionais | 284 | 2.794 | 7,0% | 23% | original 41 / Carolina 32 / reescrita 27 |
| 12 | Esportes | 275 | 2.724 | 6,8% | 24% | reescrita 37 / original 32 / Carolina 31 |
| 7 | Empresas, transportes e instituições | 286 | 2.700 | 6,8% | 22% | Carolina 35 / original 34 / reescrita 30 |
| 9 | Idade Média, nobreza e Igreja | 258 | 2.615 | 6,5% | 22% | reescrita 34 / original 34 / Carolina 33 |
| 14 | Tecnologia e conceitos técnicos | 288 | 2.550 | 6,4% | 23% | Carolina 37 / reescrita 35 / original 28 |
| 5 | Línguas, mitologia e costumes | 272 | 2.462 | 6,2% | 23% | Carolina 43 / reescrita 30 / original 27 |
| 0 | Guerras, conflitos e política internacional | 255 | 2.422 | 6,1% | 22% | reescrita 36 / original 32 / Carolina 32 |
| 13 | Espécies e biodiversidade | 220 | 2.317 | 5,8% | 19% | reescrita 35 / original 34 / Carolina 31 |
| 4 | Ciências e medicina | 225 | 2.108 | 5,3% | 23% | Carolina 39 / reescrita 32 / original 29 |
| 3 | Arquitetura, monumentos e patrimônio | 206 | 2.061 | 5,2% | 20% | reescrita 40 / original 30 / Carolina 29 |
| 10 | Cinema, quadrinhos e jogos | 200 | 1.936 | 4,8% | 22% | reescrita 42 / Carolina 29 / original 29 |
| 11 | Música | 180 | 1.741 | 4,4% | 23% | reescrita 38 / original 33 / Carolina 28 |
| 1 | Astronomia e espaço | 112 | 1.145 | 2,9% | 21% | reescrita 37 / original 33 / Carolina 30 |

Tabela em CSV: [macroareas.csv](separacao-dataset-base/dados/macroareas.csv).
Leituras para o relatório:

- O pool cobre todas as áreas com fração quase constante (19–24%): a cota por
  tema não favoreceu nenhuma região do mapa.
- As áreas com menor fração no pool (Política/eleições 19%, Espécies 19%,
  Arquitetura 20%) são as que têm mais quase duplicatas ou temas muito
  populosos e repetitivos; a cota √n as achata de propósito.
- A Carolina forma regiões próprias: "Política, eleições e sociedade" é 80%
  Carolina (notícias); no `fig_map.png` aparece em cima à esquerda.
- Distâncias no UMAP são aproximadas: vizinhança local é informativa, distância
  entre regiões afastadas não é.

### 4.7 pool — cotas, versão e ordem

`PoolSettings` usados (registrados em `pool.json`): `size=600000`,
`alpha=0.5`, `seed=20261128`, `min_chars=400`, `max_chars=40000`,
`format_weights={}` (pesos iguais).

1. **Elegibilidade por tamanho**: 400–40.000 caracteres → 5.859.981 entradas
   elegíveis. Textos longos multiplicam o custo do gerador (o documento inteiro
   vai em cada par); curtos sustentam poucas tarefas.
2. **Capacidade** de cada tema = número de unidades com ao menos uma versão
   elegível. Todos os 4.096 temas têm candidatas.
3. **Cota** ∝ capacidade^α, com α = 0,5 (raiz quadrada), limitada à capacidade;
   o algoritmo `allocate` redistribui iterativamente o que sobra dos temas
   saturados e entrega as últimas vagas uma a uma pela maior fração. Cota
   proporcional (α = 1) repetiria o desequilíbrio (milhares de jogadores,
   espécies, municípios); cota igual (α = 0) daria a temas minúsculos e
   repetitivos o peso dos grandes. Nos primeiros 300 mil, cada tema contribui
   com 10 a 190 documentos, mediana 73 (`fig_quota.png`).
4. **Unidades dentro do tema**: permutação aleatória semeada; entram as
   primeiras `cota` unidades.
5. **Ordem global**: a k-ésima unidade de um tema recebe prioridade
   `(k + U(0,1)) / cota_do_tema`; ordenar por prioridade intercala os temas na
   proporção das cotas. Assim **todo prefixo é uma seleção balanceada**:

| Prefixo | Temas | Maior tema | Originais | Reescritas | Carolina |
|---:|---:|---:|---:|---:|---:|
| 217 mil | 4.096 | 0,063% | 37,7% | 40,2% | 22,1% |
| 300 mil | 4.096 | 0,063% | 37,7% | 40,3% | 22,0% |
| 600 mil | 4.096 | 0,063% | 37,7% | 40,3% | 22,0% |

6. **Uma versão por unidade, formatos equilibrados**: percorrendo a ordem, se a
   unidade tem versões Wikipedia (original ou estilos), entra a do formato mais
   abaixo da sua parcela-alvo (déficit = contagem − alvo × escolhidos), com
   desempate sorteado. Unidades só da Carolina mantêm o gênero (sorteio entre
   versões, se houver mais de uma). Numa unidade mista (cópia da Carolina unida
   a um original da Wikipedia), só as versões Wikipedia concorrem: a cópia da
   Carolina nunca é a escolhida.

Formatos no pool de 600 mil: `original` 226.425; cada estilo de reescrita
26.833–26.834 (perfeitamente equilibrados entre si); Carolina Instructional
63.149, Journalistic 61.383, Virtual Forum 4.935, Academic 1.191, Pedagogical 770,
Entertainment 236, Juridical 210, Literary 178, Commercial 17, Legislative 1.
Os originais ficam acima da parcela-alvo porque a maioria das unidades de
original é unitária (só tem o original), então não há outra versão a escolher.

### 4.8 dataset — materialização e publicação

- Linhas de origem completas, na ordem do pool, com todas as colunas originais
  mais `pool_rank`, `topic_id`, `format`, `article_id`, `source_file`,
  `source_row` (e, depois da rotulagem, `sft_applicable_tasks`).
- Splits: **`train` = posições 0–299.999**, **`reserve` = 300.000–599.999**;
  6 Parquets de 50 mil linhas por split (12 arquivos, ~860 MB), SHA-256 de cada
  um em [pool_manifest.json](evidence/local/runs/carolina-task-labels-v1/selection/dataset/pool_manifest.json).
  Mediana de 2.289 (train) e 2.284 (reserve) caracteres; ambos cobrem os 4.096 temas.

| Split | Reescritas | Originais | Carolina |
|---|---:|---:|---:|
| train | 120.766 | 113.129 | 66.105 |
| reserve | 120.739 | 113.296 | 65.965 |

- Publicação gated sem janela de exposição: repositório criado privado, 12
  arquivos enviados e conferidos por tamanho e SHA-256, acesso controlado
  manual ligado, só então visível. Commit inicial da organização `c4930379`;
  cópia pessoal `costadev00/cutia-sft-base-pool-v1` em `192ed7f2`, arquivos
  idênticos.
- Estado atual para citar (pool + rótulos v2 nos dois splits):
  `br-llm-data/cutia-sft-base-pool-v1@8f75d38464c79c64da5c66fe657dc1837834e140`.

## 5. Resultado: pool contra amostra aleatória

Mesmo tamanho (600 mil), mesmas entradas elegíveis:

| Indicador | Pool | Amostra aleatória |
|---|---:|---:|
| Documentos que repetem uma unidade já escolhida | **0** | 157.609 |
| Unidades distintas | 600.000 | 442.391 |
| Temas cobertos | 4.096 | 4.096 |
| Entropia entre temas (máximo 12 bits) | **11,960** | 11,539 |
| Maior tema | **0,063%** | 0,184% |
| Reescritas / originais / Carolina | 40,3% / 37,7% / 22,0% | 81,4% / 8,4% / 10,2% |
| Mediana de caracteres | 2.286 | 2.415 |

Figura: `report_figures/fig_pool_random.png`.

## 6. Registro de decisões

Justificativas com * são inferências deste resumo, não registros da época.

| Decisão | Alternativas consideradas | Por quê |
|---|---|---|
| Selecionar um pool em vez de rotular 5,9 M | rotular tudo com Muse (~36 dias) ou com Qwen (reprovado) | ~217 mil docs bastam para 4,2 M instruções |
| Ligar reescritas ao artigo por hash exato do texto upstream | similaridade de embeddings | HIGH não tem id; o upstream tem texto idêntico; 100% de cobertura, sem erro de limiar |
| Um representante por família, estilo mais próximo de prosa | média das versões; todas as versões | barato (1,7 M vetores em vez de 5,9 M); estilos `math`/`table` ficam longe do assunto no espaço de embeddings |
| Qwen3-Embedding-0.6B, 512 tokens | modelo maior, texto inteiro | 72 min nas 4 GPUs; o início do texto basta para identificar o assunto* |
| k-means esférico, k = 4.096 | HDBSCAN, k menor | rápido em GPU*, temas de ~400 famílias como estrato de cota; sem varredura de k registrada |
| Quase duplicatas só dentro do tema | busca global (ANN) | custo quadrático controlado*; cópias tendem a cair no mesmo tema* (não medido) |
| τ = 0,92 por medição por tipo de par | τ = 0,593 calibrado em reescritas | 0,593 colapsava artigos distintos (85%); 0,92 pega 70% das cópias e 0,35% de distintos |
| Cota ∝ √unidades | proporcional; igual | meio-termo entre fidelidade e diversidade |
| Ordem intercalada por prioridade | ordem por tema; aleatória | qualquer prefixo é balanceado; permite rotular 300 mil e gerar com 217 mil |
| Formato com maior déficit | sorteio uniforme de versão | equilibra os nove estilos (26,8 mil cada) |
| 400–40.000 caracteres | sem filtro | custo do gerador e densidade de tarefas |
| Splits `train`/`reserve` como metades da ordem | split aleatório | `reserve` é a continuação da prioridade, não teste independente |

## 7. Limitações e ressalvas (manter no relatório)

- **"Sem repetição" = nenhuma unidade da heurística repetida**, não unicidade
  semântica garantida: embeddings só veem os 512 primeiros tokens, a busca é
  limitada ao tema e o limiar pode unir ou separar errado (30% das cópias
  Carolina-de-Wikipedia ficam abaixo de 0,92).
- **Original × reescrita do mesmo artigo não são ligados por id.** Só se unem
  se o cosseno passar de 0,92 (0,65% dos originais em relação à família de
  reescritas mais próxima; 20% passam de 0,85). Portanto o mesmo artigo pode
  entrar uma vez como original e outra como reescrita. **Não foi medido**
  quantos artigos têm as duas formas no pool; ver seção 9.
- 12 entradas upstream ambíguas e 494 divergências de estilo, apesar de 100% de
  ligação; 132 famílias com estilo repetido.
- k = 4.096, α = 0,5 e 25 iterações sem estudo de sensibilidade registrado.
- K-means em float16, 25 iterações fixas: a partição depende da semente.
- As 16 grandes áreas e seus nomes são para visualização (script avulso, nomes
  por LLM); não são categorias validadas e não entram na seleção.
- `reserve` não é conjunto de teste independente: é a segunda metade da mesma
  ordem de prioridade, com a mesma distribuição.

## 8. Reprodução e localização dos artefatos

Comando (checkout atual; caminhos antigos `/home/matheuscm/sft-dataset-creator`
foram migrados para `/home/matheuscm/Corpus2Instruct`, ver
[migracao-corpus2instruct.md](migracao-corpus2instruct.md)):

```bash
.venv/bin/dataset-task-labeler select --work-dir runs/carolina-task-labels-v1 \
  --pool-size 600000 --clusters 4096 --threshold 0.92 --alpha 0.5 \
  --min-chars 400 --max-chars 40000 --train-size 300000 --reserve-size 300000
# fases: catalog upstream families embed topics pool dataset (--phase X, --redo)
# atenção: o padrão de --pool-size é 300000; o pool publicado usou 600000
```

Precisa do dataset gated baixado na revisão fixa (fase de preparação do
rotulador), 4 GPUs para `embed` (vLLM 0.20) e CUDA para `topics`.

| O quê | Onde |
|---|---|
| Código da seleção | `tools/dataset_task_labeler/dataset_task_labeler/selection/` |
| Resumos JSON de cada fase | `docs/evidence/local/runs/carolina-task-labels-v1/selection/` (no Git) |
| Parquets grandes (catalog 161 MB, families 196 MB, upstream_links 177 MB, topics 15 MB, pool 10 MB) e embeddings (~3,4 GB) | em `runs/carolina-task-labels-v1/selection/` e no [backup privado no Hugging Face](evidence/cluster-backup.json); não estão no Git |
| Dataset materializado | HF `br-llm-data/cutia-sft-base-pool-v1` (gated) |
| Mapa: script, nomes, exemplos, tabela por área | [separacao-dataset-base/](separacao-dataset-base/) |
| Pontos do mapa (40 mil, `points.json`) | [Suplemento privado do relatório](evidence/report-supplement.json), junto com HTML, CSV e matrizes de vizinhos |
| Números e exemplos citados no LaTeX | [report_data.json](separacao-dataset-base/dados/report_data.json) (inclui `quota.capacity` por tema), gerado por [report_data.py](separacao-dataset-base/scripts/report_data.py) |
| Figuras do LaTeX | `report_figures/`, geradas por [report_figures.py](separacao-dataset-base/scripts/report_figures.py) |

Os scripts em `separacao-dataset-base/scripts/` são cópias fiéis dos que rodaram
em 28/11 (antes em `/tmp`): têm o caminho antigo fixo em `WORK`; o mapa usou um
ambiente separado com `umap-learn`, não incluído no projeto.

## 9. Lacunas para fechar antes do relatório

1. Medir a sobreposição original × reescrita do mesmo artigo no pool (por
   título do original contra o título do artigo upstream, se o upstream tiver
   título; ou por similaridade ≥ 0,85 entre unidades escolhidas).
2. Justificar ou testar k = 4.096 e α = 0,5 (ex.: entropia e repetição para
   α ∈ {0, 0,25, 0,5, 0,75, 1}); hoje são valores de projeto.
3. Quantificar a precisão da união a 0,92 com uma amostra manual de pares
   (hoje: inspeção qualitativa de amostras).
4. O mapa usa uma amostra; se o relatório citar frações por área como do pool
   inteiro, recalcular sobre `pool.parquet` + `topics.parquet`.
5. Atualizar no LaTeX: o pool publicado hoje está em `8f75d384` (com rótulos),
   não em `c4930379`.
