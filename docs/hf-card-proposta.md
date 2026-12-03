---
language:
- pt
license: other
pretty_name: CutIA — pool de documentos base para SFT (v1)
task_categories:
- text-generation
size_categories:
- 100K<n<1M
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: reserve
    path: data/reserve-*
dataset_info:
  features:
  - name: meta
    dtype: string
  - name: text
    dtype: string
  - name: __target__
    dtype: string
  - name: __domain__
    dtype: string
  - name: __stratum__
    dtype: string
  - name: __source__
    dtype: string
  - name: __perplexity__
    dtype: float64
  - name: id
    dtype: string
  - name: title
    dtype: string
  - name: subset
    dtype: string
  - name: prompt_id
    dtype: string
  - name: pool_rank
    dtype: int64
  - name: topic_id
    dtype: int32
  - name: format
    dtype: string
  - name: article_id
    dtype: string
  - name: source_file
    dtype: string
  - name: source_row
    dtype: int64
  - name: sft_applicable_tasks
    list: string
---

# CutIA — pool de documentos base para SFT (v1)

Seleção de 600.000 documentos do [Carolina_Wikipedia26TF_HIGH](https://huggingface.co/datasets/br-llm-data/Carolina_Wikipedia26TF_HIGH) (revisão `795a07d1dbe6c80ce91000aef59577b878aff2aa`), escolhidos para gerar instruções de SFT com a maior diversidade possível de assunto e de formato. Nenhuma unidade de assunto se repete: cada documento é a única versão escolhida do seu artigo ou do seu grupo de quase duplicatas, pela heurística descrita abaixo.

## Splits

| Split | Documentos | Posições no pool (`pool_rank`) | Uso |
|---|---:|---|---|
| `train` | 300.000 | 0 a 299.999 | rotulado, com `sft_applicable_tasks` disponível |
| `reserve` | 300.000 | 300.000 a 599.999 | rotulado, na ordem original da reserva do pool |

Os documentos estão na ordem do pool: qualquer começo de um split é, por si só, uma seleção equilibrada entre os temas.

## Como foram escolhidos

1. **Versões do mesmo artigo.** As 4.768.046 reescritas da Wikipedia do conjunto de origem foram ligadas ao artigo de onde vieram pelo texto exato em `br-llm-data/wikipedia_rephrase_pt` (revisão `b483a3205e6370a7e1d93b95faf06b342e23f223`): 557.661 artigos, quase todos com os nove estilos.
2. **Quase duplicatas.** Um representante por família foi codificado com `Qwen/Qwen3-Embedding-0.6B` (revisão `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, 512 tokens iniciais). Famílias de um mesmo tema com similaridade de cosseno de pelo menos 0,92 viraram uma só unidade, sobretudo páginas da Wikipedia repetidas dentro da Carolina. Restaram 1.366.398 unidades.
3. **Temas.** Os representantes foram agrupados em 4.096 temas (k-means esférico). Cada tema recebe uma cota proporcional ao seu número de unidades elevado a 0,5: temas pequenos ganham relativamente mais espaço, e temas grandes e repetitivos relativamente menos.
4. **Uma versão por unidade**, escolhida para equilibrar os formatos (artigo original e nove estilos de reescrita). Documentos da Carolina mantêm o seu gênero.
5. **Tamanho.** Só entram textos de 400 a 40.000 caracteres.
6. **Ordem.** Os temas são intercalados na proporção das cotas (semente 20261128).

## Composição

| | `train` | `reserve` |
|---|---:|---:|
| carolina | 22,0% | 22,0% |
| wikipedia | 37,7% | 37,8% |
| wikipedia_rephrase_pt | 40,3% | 40,2% |
| temas cobertos | 4.096 | 4.096 |
| mediana de caracteres | 2.289 | 2.284 |

Comparação com uma amostra aleatória do mesmo tamanho (600.000 documentos, os dois splits juntos):

| | Seleção | Amostra aleatória |
|---|---:|---:|
| documentos que repetem uma unidade já escolhida | 0 | 157.609 |
| uniformidade entre os temas (entropia, máximo 12 bits) | 11,96 | 11,54 |
| maior tema | 0,063% | 0,184% |

Formatos nos dois splits: `original` 226.425, `carolina:Instructional` 63.149, `carolina:Journalistic` 61.383, `table_pt` 26.834, `article_pt` 26.834, `commentary_pt` 26.834, `discussion_pt` 26.834, `tutorial_pt` 26.834, `math_pt` 26.834, `narrative_pt` 26.834, `explanation_pt` 26.834, `faq_pt` 26.833, `carolina:Virtual Forum` 4.935, `carolina:Academic` 1.191, `carolina:Pedagogical` 770, `carolina:Entertainment` 236, `carolina:Juridical` 210, `carolina:Literary` 178, `carolina:Commercial` 17, `carolina:Legislative` 1.

## Colunas

Todas as colunas do conjunto de origem, sem alteração, e estas:

| Coluna | Conteúdo |
|---|---|
| `sft_applicable_tasks` | lista de tarefas aplicáveis ao documento; `[]` indica avaliado sem tarefa aplicável |
| `pool_rank` | posição do documento no pool (0 é o primeiro) |
| `topic_id` | tema do documento (0 a 4.095) |
| `format` | `original`, o estilo de reescrita (`faq_pt`, `table_pt`, …) ou `carolina:<gênero>` |
| `article_id` | id do artigo de origem em `wikipedia_rephrase_pt`, para reescritas; vazio nos demais |
| `source_file`, `source_row` | arquivo e linha do conjunto de origem, na revisão `795a07d1dbe6c80ce91000aef59577b878aff2aa` |

## Limitações

- **Deduplicação heurística.** As unidades vêm de embeddings dos 512 primeiros tokens, comparados só dentro do mesmo tema e com limiar 0,92. Originais da Wikipedia e reescritas do mesmo artigo só se unem acima desse limiar, então um mesmo artigo pode aparecer uma vez como original e outra como reescrita.
- **Rótulos sem validação humana.** O classificador foi escolhido num piloto na taxonomia v1, contra uma referência automática de um modelo GPT em 205 documentos de teste: precisão macro 0,956 e recall 0,909 nas 25 tarefas, e 0,879 / 0,793 nas nove tarefas que mais distinguem documentos. A referência marca em média 22 das 25 tarefas por documento. A taxonomia v2 publicada não foi reavaliada.
- **`reserve` não é um conjunto de teste independente:** é a continuação da mesma ordem de prioridade do pool, com a mesma distribuição.

## Licenças

Conjunto composto. Os artigos da Wikipedia e as suas reescritas seguem a licença da Wikipedia (CC BY-SA), com atribuição e compartilhamento pela mesma licença. Os documentos da Carolina trazem a licença de cada documento no cabeçalho TEI da coluna `meta`. Confira a licença de cada componente antes de redistribuir.

## Rotulagem de tarefas

Rotulagem automática concluída em `train` e `reserve`, com 300.000 documentos por split na taxonomia de 25 tarefas `task-labels-v2`. A coluna `sft_applicable_tasks` é uma lista de strings em ambos os splits. Uma lista vazia (`[]`) significa que o documento foi avaliado e nenhuma tarefa foi considerada aplicável.

| Split | Documentos rotulados | Listas vazias | Manifesto |
|---|---:|---:|---|
| `train` | 300.000 | 22 | [manifesto do train](task_labels_manifests/train.json) |
| `reserve` | 300.000 | 13 | [manifesto da reserve](task-labels-v2/reserve/manifest.json) |

O classificador principal foi [`RedHatAI/Muse-Glimmer-30B-FP8-block`](https://huggingface.co/RedHatAI/Muse-Glimmer-30B-FP8-block), revisão `024ba7df2e23285cdb72616eb624c5b514ebceb1`. Os documentos encaminhados à revisão foram avaliados por [`google/gemma-4-31B-it-qat-w4a16-ct`](https://huggingface.co/google/gemma-4-31B-it-qat-w4a16-ct), revisão `52f3f65bc7a02d555763bc923bd1d9094898219d`. Os manifestos registram configurações, fingerprints, cobertura e hashes dos arquivos de cada split.

Os rótulos têm `validation_kind=unvalidated` e `human_validated=false`: a conclusão da rotulagem automática não certifica sua qualidade por avaliação humana. Os Parquets contêm os documentos e suas tarefas aplicáveis; a geração dos pares de instrução e resposta SFT é uma etapa posterior.

Estado conferido em 3 de dezembro de 2026. A atualização desta documentação preserva os Parquets e os manifestos de ambos os splits.
