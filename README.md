# Corpus2Instruct

Construção de datasets base em português: seleção por diversidade,
classificação de tarefas e geração rastreável de SFT.

```mermaid
flowchart LR
    A[Corpus de origem] --> B[Famílias, temas e quase duplicatas]
    B --> C[Pool: 600 mil documentos]
    C --> D[Muse FP8 + revisão Gemma]
    D --> E[Documentos com tarefas v2 no HF]
    P[Piloto de classificadores v1] --> D
    P -. Experimento posterior .-> F[BERTimbau v1]
    E -. Etapa posterior .-> G[Geração de instruções SFT]
```

**Construção concluída em 03/12/2026:** o
[cutia-sft-base-pool-v1](https://huggingface.co/datasets/br-llm-data/cutia-sft-base-pool-v1)
contém dois splits rotulados de 300 mil documentos, com **11.771.839 pares
possíveis** (5.863.803 em `train`). Os rótulos publicados foram produzidos por
**Muse FP8 + Gemma**, sem validação humana. A geração SFT completa ainda depende
da escolha do gerador. **BERTimbau foi avaliado depois, somente como experimento
v1**; não produziu nem certifica os rótulos v2 publicados.

## Escrever o relatório

| Leitura | Conteúdo |
|---|---|
| **[Comece pelo roteiro](docs/relatorio-classificador-dataset.md)** | Estrutura, resultados, limites e fonte primária de cada seção |
| [Seleção e agrupamento](docs/separacao-dataset-base.md) | Famílias, embeddings, temas, cotas e comparação com amostra aleatória |
| [Formatos do classificador](docs/formatos-resposta-rotulador.md) | `mask`, `ids`, `named`, referência e decisão do piloto |
| [Experimento BERTimbau](docs/bertimbau-teste.md) | Método, métricas por tarefa, comparação e limitações |
| [Inventário de evidências](docs/evidence/README.md) | Manifestos, hashes, fontes preservadas e backup privado |
| [Retomada em outra máquina](docs/retomada.md) | Instalação, recuperação dos estados e caminhos |

O roteiro e as evidências pequenas bastam para escrever; os bancos completos
ficam no backup privado. O [LaTeX](report.tex) é um rascunho histórico, anterior
à conclusão da rotulagem e ao teste BERTimbau.

## Clonar e preparar

Python 3.11+ (recomendado: 3.12); acesso ao repositório privado no GitHub.

```bash
git clone https://github.com/C4AI/Corpus2Instruct.git
cd Corpus2Instruct
python3 tools/bootstrap.py
.venv/bin/corpus2instruct --help
```

Restaure sua `.env` salva na raiz para operações autenticadas. O bootstrap
instala os três comandos em CPU; modelos e inferência GPU são opcionais.
Verificação: `python3 tools/bootstrap.py --test`.
Próximas etapas: [geração CutIA](docs/geracao-cutia.md),
[tarefas e contratos](docs/assigned-pairs.md), [rotulagem Muse](docs/rotulagem-muse.md).

## Citação e licença

MONTEIRO, M. C. **Corpus2Instruct.** Versão 0.4.0, 2026.
[Citação](CITATION.cff) · [Créditos](CREDITS.md) ·
[MIT para o código](LICENSE) · [Licenças dos componentes](THIRD_PARTY_NOTICES.md).
