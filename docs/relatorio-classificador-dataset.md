# Roteiro do relatório: construção do dataset base CutIA

Ponto de partida para escrever após o desligamento. Conferido em **03/12/2026**.
O objeto é o **pool de documentos com tarefas aplicáveis**, desde a seleção até
sua rotulagem. A geração de instruções/respostas SFT é uma etapa posterior.
O [LaTeX existente](../report.tex) retrata 28/11: aproveite a narrativa,
substituindo estados provisórios pelos resultados e fontes abaixo.

## 1. Contexto e estrutura sugerida

A pergunta de projeto foi como selecionar documentos diversos de um corpus
com muitas reescritas e identificar quais tarefas cada documento comporta.
O piloto dos classificadores antecedeu a decisão de selecionar o pool;
na exposição metodológica, descreva primeiro a seleção e depois a rotulagem.
O BERTimbau é um **experimento posterior**, sem participação nos rótulos publicados.

```mermaid
flowchart LR
    A["Corpus: 5.908.040 linhas"] --> B["Famílias: origem + texto exato"]
    B --> C["Embeddings e 4.096 temas"]
    C --> D["Quase duplicatas: 1.366.398 unidades"]
    D --> E["Cotas, formatos e tamanho"]
    E --> F["Pool: 600.000 documentos"]
    F --> G["Muse FP8 + revisão Gemma"]
    G --> H["Documentos com tarefas v2 no HF"]
    I["Piloto v1 + rótulos Muse"] --> J["BERTimbau: experimento posterior"]
```

| Seção do relatório | Pergunta e evidência principal |
|---|---|
| Motivação e corpus | Por que uma amostra aleatória repetiria artigos e formatos? Corpus original e catálogo. |
| Agrupamento | Como ligar reescritas e reduzir quase duplicatas? Famílias, embeddings, temas e unidades. |
| Seleção | Como distribuir 600 mil vagas? Cotas, formatos, tamanho e ordem intercalada. |
| Classificador | Por que Muse/named e Gemma? Piloto v1, formatos e referência automática. |
| Entrega | O que está efetivamente publicado? Dois manifestos v2 e revisão fixa do HF. |
| Experimento adicional | O que o BERTimbau sugere sobre distilação e custo? Script, JSON e limitações. |
| Limitações | O que não foi validado? Semântica dos grupos, qualidade humana, v2 e generalização. |

## 2. Seleção e agrupamento: o método executado

Fonte: `br-llm-data/Carolina_Wikipedia26TF_HIGH`, revisão
`795a07d1dbe6c80ce91000aef59577b878aff2aa`. O `train` tem **5.908.040 linhas**:
4.768.049 reescritas, 622.425 Carolina e 517.566 Wikipedia. Título+texto
resultam em **5.908.023 entradas únicas**. O `validation` de 310.784 linhas
não integra o pool.

1. **Origem das versões:** hashes exatos ligaram 4.768.046 reescritas únicas
   ao upstream `wikipedia_rephrase_pt@b483a3205e6370a7e1d93b95faf06b342e23f223`:
   **557.661 famílias de artigos**. Carolina e originais começaram como
   famílias próprias; total de **1.697.638 representantes**.
2. **Representação:** `Qwen3-Embedding-0.6B`, revisão
   `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, primeiros **512 tokens**,
   1.024 dimensões. K-means esférico: **4.096 temas**, 25 iterações.
3. **Quase duplicatas:** dentro de cada tema, ligações com cosseno ≥**0,92**
   formaram componentes conexos: **1.366.398 unidades operacionais**.
4. **Escolha:** textos de **400–40.000 caracteres**, uma versão por unidade,
   cotas proporcionais à **raiz quadrada das unidades elegíveis** de cada tema
   e preferência por formatos menos representados.
5. **Ordem:** temas intercalados pelas cotas, semente **20261128**. Os primeiros
   300 mil documentos são `train`; os seguintes 300 mil, `reserve`.

| Indicador, 600.000 documentos | Pool | Amostra aleatória |
|---|---:|---:|
| Repetições da mesma unidade operacional | 0 | 157.609 |
| Temas cobertos | 4.096 | 4.096 |
| Entropia de temas, máximo 12 bits | 11,9598 | 11,5389 |
| Maior tema | 0,0633% | 0,1835% |
| Reescritas / originais / Carolina | 40,3% / 37,7% / 22,0% | 81,4% / 8,4% / 10,2% |

**Limite da conclusão:** ausência de repetição da unidade da heurística não
prova unicidade semântica. A busca se limita ao tema e ao início dos textos;
componentes conexos podem reunir pares abaixo do limiar por transitividade.
Originais e reescritas não foram ligados por ID de artigo. O upstream ainda
registrou 12 entradas reclamadas por múltiplos artigos e 494 divergências de
estilo. O mapa UMAP e suas 16 áreas são visualização exploratória, sem função
nas cotas ou validação temática humana. [Dossiê completo](separacao-dataset-base.md).

## 3. Classificador: escolha no piloto v1

Uma chamada avalia 25 rubricas como `0` inaplicável, `1` aplicável ou `2`
incerta. A saída `named` contém uma linha `nome=dígito` por tarefa, com
prefixo fixo, gramática e decodificação gulosa. O Gemma revisa incertezas e
contextos longos; incertezas finais são omitidas da lista e auditadas.

Referência: **GPT `gpt-6.2-astra`, esforço alto**, anotação cega às previsões
locais, 410 documentos, US$ 66,840192. A amostra contém 400 documentos
estratificados por fonte/comprimento e dez adicionais de intenção; 409 famílias
foram divididas em **205 documentos de calibração e 205 de teste**.
A anotação humana dupla planejada não foi realizada.

Metas: precisão macro conservadora ≥0,90, recall ≥0,85 e cobertura do gabarito
≥0,95. A cobertura mede células da referência com decisão 0/1; não mede a
fração de documentos que um modelo processou corretamente. As métricas
conservadoras penalizam as células incertas da referência.

| Principal / formato, após revisão quando aplicável | Precisão | Recall | Docs/s¹ |
|---|---:|---:|---:|
| Qwen3-8B / named | 0,9540 | 0,7800 | 12,50 |
| Qwen3-8B / ids | 0,9159 | 0,7788 | 16,57 |
| Qwen3-8B / mask | 0,8932 | 0,9306 | 19,87 |
| Qwen3-4B / named | 0,9417 | 0,7091 | 17,91 |
| Qwen3-4B / ids | 0,8941 | 0,9529 | 22,82 |
| Qwen3-4B / mask | 0,8858 | 0,9677 | 30,04 |
| **Muse Glimmer 30B FP8 / named** | **0,9564** | **0,9090** | **1,89** |
| Gemma 4 31B QAT sozinho | 0,9554 | 0,6935 | — |

¹ Primeira passagem no benchmark de 10 mil documentos, quatro RTX 4000 Ada de
20 GB; Qwen em quatro réplicas TP=1, Muse em uma TP=4. Gemma revisor atingiu
2,54 docs/s em 2×TP=2, contra 1,45 em TP=4. **Só Muse/named passou as três
metas no piloto v1.** A taxa acima não inclui toda a revisão da produção.

A referência marca em média 22,1 tarefas/documento; 16 são quase universais.
Nas nove tarefas mais discriminativas, Muse tem **P=0,8790 / R=0,7927**.
`intent_classification`: **0,51 / 0,6711**; recall de `sentiment_exact`:
**0,3594**. Aprovação macro não significa aprovação de cada tarefa nem acerto
humano. O teste de formatos mede degeneração das saídas, sem demonstrar
que o modelo compreendeu o texto. [Formatos e métricas](formatos-resposta-rotulador.md).

## 4. O dataset efetivamente publicado

Cite a revisão com os dois splits rotulados:
**[`8f75d38464c79c64da5c66fe657dc1837834e140`](https://huggingface.co/datasets/br-llm-data/cutia-sft-base-pool-v1/tree/8f75d38464c79c64da5c66fe657dc1837834e140)**.
São documentos e listas `sft_applicable_tasks`, sem instruções/respostas SFT.

| Resultado observado | train | reserve |
|---|---:|---:|
| Documentos rotulados | 300.000 | 300.000 |
| Listas vazias: avaliado sem tarefa aplicável | 22 | 13 |
| Documentos com decisão da revisão | 24.297 (8,099%) | 29.578 (9,859%) |
| Pares documento–tarefa possíveis | 5.863.803 | 5.908.036 |
| Média de tarefas por documento | 19,5460 | 19,6935 |
| Documentos truncados | 0 | 0 |

Total: **11.771.839 pares possíveis**. Principal efetivo: **RedHat Muse FP8**,
revisão `024ba7df2e23285cdb72616eb624c5b514ebceb1`; Gemma QAT revisor:
`52f3f65bc7a02d555763bc923bd1d9094898219d`. Train usou Muse TP=4 e Gemma
2×TP=2; reserve foi executada em outra máquina, com ambos em TP=2.
O perfil posterior Meta BF16 não produziu estes rótulos.

A taxonomia publicada é **v2**: duas tarefas antigas foram incorporadas a
outras e entraram `numerical_reasoning` e `procedural_qa`; 21 critérios ficaram
iguais. Houve smoke, **sem reavaliação de qualidade**. Ambos os manifestos
registram `validation_kind=unvalidated` e `human_validated=false`.
`reserve` é a segunda metade da mesma prioridade; não é teste independente.
As licenças são por componente/documento, conforme o card e `meta`.

## 5. BERTimbau: experimento posterior, separado da entrega

Em 03/12, BERTimbau-base aprendeu os rótulos Muse **v1** em 9.733 documentos,
com 512 separados para concordância com o professor; os 410 IDs da referência
GPT foram excluídos. O teste usa os mesmos 205 documentos de teste do GPT.
A exclusão foi por ID: **2/205 testes compartilham unidade com o treino**,
segundo a heurística de quase duplicatas (um também por família de artigo).
Entrada de 512 tokens, três épocas, uma semente e nenhuma avaliação humana.

| Decisão BERTimbau | Precisão macro | Recall macro | P / R nas nove tarefas |
|---|---:|---:|---:|
| Limiar fixo 0,5 | 0,9586 | 0,9052 | 0,8849 / 0,7767 |
| Limiares por tarefa ajustados nos 205 de calibração | 0,9492 | 0,9608 | 0,8588 / 0,8976 |

**Leitura permitida:** há sinal exploratório de que um encoder pequeno pode
imitar o professor nesta amostra. Os resultados ultrapassam os limiares
numéricos v1 neste recorte, sem constituir aprovação formal da configuração.
Não demonstram empate estatístico, superioridade, substituição do Muse ou
qualidade da rotulagem v2. O recálculo do Muse nesse script zera dois casos
`long`: use o baseline oficial do piloto para descrever o sistema completo.

**Controles sem aprendizado** (mesmo teste, mesma função): marcar todas as
tarefas dá 0,8849 / 1,0000 (nove tarefas: 0,680 / 1,000); BERTimbau sem ajuste
fica em ~0,85 / 0,40–0,56 conforme a semente (saída aleatória). O **zero-shot
por similaridade** documento–rubrica (Qwen3-Embedding, limiares da calibração)
dá **0,9101 / 0,9597**, marcando 23,4 das 25 tarefas por documento, com AUC
média de 0,655 e nove tarefas em 0,750 / 0,907. Ou seja, **a meta macro de 25
tarefas, com esta referência permissiva, aprova até um classificador quase
trivial**: compare sistemas pelas nove tarefas discriminativas.
[Script](bertimbau-teste/zeroshot_similarity.py) ·
[resultado](bertimbau-teste/zeroshot_report.json).

Treino observado: **347,2 s**. Inferência medida: **319,6 docs/s**, uma GPU,
lote 64 e texto previamente tokenizado/truncado; não comparar diretamente com
a vazão do pipeline LLM de quatro GPUs nem tratar projeções de quatro réplicas
como medidas. Os pesos BERT treinados não foram salvos.
[Experimento e limitações](bertimbau-teste.md) ·
[script](bertimbau-teste/bertimbau_probe.py) ·
[JSON por tarefa](bertimbau-teste/bertimbau_report.json) ·
[log](bertimbau-teste/run.log).

## 6. Fontes para escrever e conferir

| Seção / afirmação | Fonte primária preservada | Interpretação permitida |
|---|---|---|
| Corpus e agrupamento | [Resumos por fase](evidence/local/runs/carolina-task-labels-v1/selection/) e [código](../tools/dataset_task_labeler/dataset_task_labeler/selection/) | Quantidades e heurísticas executadas; sem garantia de unicidade semântica. |
| Seleção e composição | [pool.json](evidence/local/runs/carolina-task-labels-v1/selection/pool.json) e [manifesto](evidence/relatorio-hf-pool.json) | Diversidade operacional frente à amostra aleatória. |
| Classificador v1 | [Decisão oficial](evidence/local/runs/carolina-task-labels-v1/pilot/automatic_decision.json), [referência](evidence/local/runs/carolina-task-labels-v1/pilot/auto_annotation/manifest.json), [métricas](../tools/dataset_task_labeler/dataset_task_labeler/auto_evaluation.py) | Concordância com GPT no piloto, sem validação humana. |
| Rubricas e formatos | [Taxonomia](../tools/dataset_task_labeler/dataset_task_labeler/taxonomy.py), [prompts](../tools/dataset_task_labeler/dataset_task_labeler/prompts.py), [teste de formatos](formatos-resposta-rotulador/format_probe.json) | Gramática válida e degeneração medida; não prova de compreensão. |
| Entrega v2 | Manifestos [train](evidence/relatorio-hf-train.json)/[reserve](evidence/relatorio-hf-reserve.json), [card e hashes](evidence/relatorio-hf-sources.json) | Cobertura publicada; qualidade v2 segue não validada. |
| BERTimbau | [JSON por tarefa](bertimbau-teste/bertimbau_report.json), [script](bertimbau-teste/bertimbau_probe.py), [log](bertimbau-teste/run.log), [zero-shot](bertimbau-teste/zeroshot_report.json), [auditoria](evidence/bertimbau-audit.json) | Distilação exploratória v1; sem equivalência demonstrada ou benchmark comum de custo. |
| Contas e proveniência | [Resumo verificável](evidence/relatorio-resumo.json) | Valores exatos dos resultados históricos; BERT tem JSON próprio. |
| Card do HF | [Publicado (retrato)](evidence/relatorio-hf-card.md), [proposta revisada](hf-card-proposta.md) | A proposta ainda não foi aplicada no HF: ajusta a frase sobre repetição e acrescenta limitações. |
| Recuperação | [Inventário](evidence/README.md), [retomada](retomada.md) | Fontes preservadas; não é necessário baixar bancos para escrever. |

Priorize **manifestos/JSON e código** para fatos; use dossiês como explicação,
LaTeX como rascunho e artifacts como apresentação. “45 horas”, “217 mil
necessários” e vazão com quatro BERTs são estimativas históricas, sem validade
como resultados medidos. Registre separadamente parâmetros, medidas e hipóteses.
