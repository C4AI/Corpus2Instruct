# Classificador e dataset base — material para o relatório

Conferido em **03/12/2026**. O [rascunho LaTeX](../report.tex) retrata 28/11;
este documento incorpora a conclusão e a publicação dos dois splits.
Os valores precisos e as origens estão no [resumo verificável](evidence/relatorio-resumo.json).

## Resultado que pode ser citado

O [cutia-sft-base-pool-v1](https://huggingface.co/datasets/br-llm-data/cutia-sft-base-pool-v1/tree/8f75d38464c79c64da5c66fe657dc1837834e140)
contém **600.000 documentos em português**, selecionados por diversidade de
tema e formato, com **25 tarefas SFT avaliadas por documento**. `train` e
`reserve` têm 300.000 documentos cada e já estão rotulados. As listas permitem
planejar **11.771.839 pares documento–tarefa**, ainda sem instruções/respostas
geradas. Os rótulos v2 são automáticos e **não validados**; a aprovação do
classificador foi medida em um piloto anterior, na taxonomia v1.

```mermaid
flowchart LR
    A["Corpus: 5.908.040 linhas"] --> B["Famílias por origem e texto exato"]
    B --> C["Embeddings + 4.096 temas"]
    C --> D["Quase duplicatas: 1.366.398 unidades"]
    D --> E["Cotas por raiz quadrada + formatos + tamanho"]
    E --> F["Pool ordenado: 600.000 documentos"]
    F --> G["Muse FP8: 25 decisões por documento"]
    G --> H["Gemma: revisão das decisões incertas"]
    H --> I["HF: documentos + tarefas aplicáveis"]
    I --> J["Etapa posterior: gerar pares SFT"]
```

## Escolha e avaliação do classificador

Cada chamada decide `0` (inaplicável), `1` (aplicável) ou `2` (incerta) para
25 rubricas, usando apenas o documento. Prefixo fixo, cache de prefixo,
decodificação gulosa e gramática reduzem custo e saídas inválidas. A resposta
final usa uma linha `nome_da_tarefa=dígito` por tarefa. O Gemma revisa as
posições incertas; incertezas restantes são omitidas da lista e auditadas.

O piloto comparou Qwen3-8B/4B FP8 em três formatos (`named`, `ids`, `mask`) e
Muse Glimmer 30B FP8. A referência foi **GPT `gpt-6.2-astra`, esforço alto**:
410 documentos, US$ 66,840192, sem acesso às previsões locais. Eram 400
documentos estratificados por fonte e comprimento, mais 10 de intenção;
409 famílias foram separadas em **205 documentos de calibração e 205 de
teste**. A anotação humana dupla prevista não foi realizada.

Meta: precisão macro ≥0,90, recall macro ≥0,85 e cobertura ≥0,95, com limites
conservadores para posições incertas na referência. Resultados oficiais v1
(pipeline com revisão, quando aplicável):

| Principal / formato | Precisão | Recall | Docs/s do principal¹ | Passou |
|---|---:|---:|---:|:---:|
| Qwen3-8B / named | 0,9540 | 0,7800 | 12,50 | não |
| Qwen3-8B / ids | 0,9159 | 0,7788 | 16,57 | não |
| Qwen3-8B / mask | 0,8932 | 0,9306 | 19,87 | não |
| Qwen3-4B / named | 0,9417 | 0,7091 | 17,91 | não |
| Qwen3-4B / ids | 0,8941 | 0,9529 | 22,82 | não |
| Qwen3-4B / mask | 0,8858 | 0,9677 | 30,04 | não |
| **Muse Glimmer 30B FP8 / named** | **0,9564** | **0,9090** | **1,89** | **sim** |
| Gemma 4 31B QAT sozinho | 0,9554 | 0,6935 | — | não |

¹ Benchmark de 10.000 documentos após aquecimento, quatro RTX 4000 Ada de
20 GB; inclui leitura, tokenização, inferência e escrita. Qwen: quatro réplicas
TP=1; Muse: uma TP=4. Gemma revisor: 2,54 docs/s em 2×TP=2, contra 1,45 em
TP=4. [Decisão e métricas originais](evidence/local/runs/carolina-task-labels-v1/pilot/automatic_decision.json).

**Interpretação:** trata-se de concordância com uma referência automática,
sem demonstração de acerto humano. A referência marca em média 22,1 tarefas
por documento; 16 tarefas são quase universais. Nas nove tarefas mais
discriminativas, o Muse fica em **0,8790 / 0,7927**, contra aproximadamente
0,68 / 1,00 de marcar tudo. No teste oficial, `intent_classification` ficou
em **0,51 / 0,6711**, e `sentiment_exact` teve recall **0,3594**.
A aprovação macro preserva esses alertas; não significa aprovação por tarefa.

O formato nomeado foi escolhido após observar repetição elevada de máscaras;
uma saída válida não demonstra leitura ou decisão correta. A diferença
`0,956 / 0,910` do teste isolado para `0,956 / 0,909` da avaliação oficial
vem de execuções distintas; use os números oficiais acima.

## Construção do pool

Fonte: `br-llm-data/Carolina_Wikipedia26TF_HIGH`, revisão
`795a07d1dbe6c80ce91000aef59577b878aff2aa`. O `train` original tem 5.908.040
linhas: 4.768.049 reescritas, 622.425 Carolina e 517.566 Wikipedia;
título+texto resultam em **5.908.023 entradas únicas**. O `validation`
original (310.784 linhas) não integra o pool.

1. Os hashes exatos ligaram **4.768.046 reescritas únicas** ao dataset
   `wikipedia_rephrase_pt@b483a3205e6370a7e1d93b95faf06b342e23f223`, formando
   **557.661 famílias de artigos**. Carolina e originais inicialmente são
   famílias próprias: **1.697.638 representantes** no total.
2. `Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` codificou
   os primeiros **512 tokens**, em 1.024 dimensões. K-means esférico formou
   4.096 temas. Dentro de cada tema, famílias com cosseno ≥**0,92** foram
   unidas por componentes conexos: **1.366.398 unidades**.
3. Entre textos de **400–40.000 caracteres**, cada tema recebeu uma cota
   proporcional à **raiz quadrada de suas unidades elegíveis**. Escolheu-se
   uma versão por unidade, favorecendo formatos ainda menos representados.
   Semente **20261128**, temas intercalados pelas cotas; os prefixos mantêm
   aproximadamente a composição planejada.
4. O dataset preserva as colunas e a ordem das linhas selecionadas, acrescenta
   `pool_rank`, `topic_id`, `format`, `article_id`, `source_file`, `source_row`
   e, após a rotulagem, `sft_applicable_tasks`.

| Indicador, 600.000 documentos | Pool | Amostra aleatória |
|---|---:|---:|
| Repetições da mesma unidade operacional | 0 | 157.609 |
| Temas cobertos | 4.096 | 4.096 |
| Entropia de temas, máximo 12 bits | 11,9598 | 11,5389 |
| Maior tema | 0,0633% | 0,1835% |
| Reescritas / originais / Carolina | 40,3% / 37,7% / 22,0% | 81,4% / 8,4% / 10,2% |

“Sem repetição” significa **nenhuma unidade da heurística repetida**. Não é
garantia de unicidade semântica: embeddings veem só o início do texto, a busca
é limitada ao tema e o limiar pode unir ou separar documentos incorretamente.
O vínculo upstream também registrou 12 entradas reclamadas por múltiplos
artigos e 494 divergências de estilo, apesar de 100% de cobertura.
[Seleção completa](evidence/local/runs/carolina-task-labels-v1/selection/pool.json)
e [manifesto do pool](evidence/relatorio-hf-pool.json).

## Rotulagem publicada: estado posterior ao rascunho

Os dois splits usam `task-labels-v2`: `short_answer` foi incorporada a
`closed_qa`, `structured_extraction` a `information_extraction`, e entraram
`numerical_reasoning` e `procedural_qa`; 21 critérios foram preservados.
Houve smoke das tarefas novas, **sem nova avaliação de qualidade**. Por isso,
ambos os manifestos registram `validation_kind=unvalidated` e
`human_validated=false`.

| Resultado observado | train | reserve |
|---|---:|---:|
| Documentos rotulados | 300.000 | 300.000 |
| Listas vazias, documentos avaliados sem tarefa | 22 | 13 |
| Documentos com decisão da revisão | 24.297 (8,099%) | 29.578 (9,859%) |
| Pares documento–tarefa possíveis | 5.863.803 | 5.908.036 |
| Média de tarefas por documento | 19,5460 | 19,6935 |
| Documentos truncados | 0 | 0 |

Checkpoint efetivamente publicado: **RedHat Muse FP8**,
`024ba7df2e23285cdb72616eb624c5b514ebceb1`, com Gemma QAT revisor
`52f3f65bc7a02d555763bc923bd1d9094898219d`. O train usou Muse TP=4 e
Gemma 2×TP=2; o manifesto da reserve registra Muse TP=2 e Gemma TP=2.
O perfil atual que aponta para Meta BF16 é uma configuração posterior;
não recebeu as métricas nem produziu estes rótulos.

O train local terminou `completed`, sem falhas ou revisão pendente, em
**30/11 às 21:42:49 (Brasília)**. Foi publicado na `main` da organização
(`e89dfcb07d9586c03ad6e4b19f5a1ce5c8c6771a`) e na cópia pessoal
(`1cb05cefbc3a9a5d8ed00e05e734963ca9829a26`). Depois, a reserve foi
incorporada à organização. Para citar o estado com ambos os splits, use
**`8f75d38464c79c64da5c66fe657dc1837834e140`**, conferido no Hub.
[Card preservado](evidence/relatorio-hf-card.md) ·
[train](evidence/relatorio-hf-train.json) ·
[reserve](evidence/relatorio-hf-reserve.json) ·
[origens e SHA-256](evidence/relatorio-hf-sources.json).

## Ajustes necessários ao finalizar o LaTeX

- Substituir “rotulagem em execução” e “reserve sem rótulos” pelos resultados
  acima; os comandos antigos de staging não descrevem a publicação atual.
- Tratar **45 horas** como estimativa do piloto. O intervalo entre a última
  retomada e a conclusão local do train foi de **49h40min39s**, incluindo
  revisão e demais etapas; não equivale a tempo puro de inferência/GPU.
- A conta histórica de ~217 mil documentos para 4,2 milhões de instruções
  usava 20,5 tarefas/doc e 94,2% de aceite. Com a média observada do train,
  a mesma hipótese dá **~228 mil documentos**. São projeções: os 11,77 milhões
  de pares possíveis não são exemplos aceitos nem medida de qualidade.
- Preservar as limitações: referência automática permissiva, teste pequeno e
  estratificado, mudança v1→v2 sem reavaliação e deduplicação heurística.
  Os splits do pool dividem uma ordem de prioridade; `reserve` não constitui
  automaticamente um conjunto de teste independente.
- Vincular as decisões de engenharia ao propósito: SQLite e fingerprints
  permitem retomada; filas por réplica e encerramento de grupos evitam
  travamentos; ambientes vLLM 0.20/0.28 separam Gemma e Muse; checksums e
  manifestos registram dados/modelos usados. Código e rubricas:
  [rotulador](../tools/dataset_task_labeler/README.md),
  [taxonomia](../tools/dataset_task_labeler/dataset_task_labeler/taxonomy.py),
  [prompts](../tools/dataset_task_labeler/dataset_task_labeler/prompts.py).

Detalhes adicionais: [seleção e agrupamento](separacao-dataset-base.md) ·
[formatos de resposta do classificador](formatos-resposta-rotulador.md).
