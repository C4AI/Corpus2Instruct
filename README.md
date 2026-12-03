# Corpus2Instruct

Seleção de documentos, classificação de tarefas e geração rastreável de SFT em português.

```mermaid
flowchart LR
    A[Corpus de origem] --> B[Famílias e diversidade]
    B --> C[Pool de 600 mil documentos]
    C --> D[Muse FP8 + revisão Gemma]
    D --> E[25 tarefas por aplicabilidade]
    E --> F[Geração local por par documento–tarefa]
    F --> G[Validação de formato e duplicatas]
    G --> H[Exports SFT]
```

**Estado em 03/12/2026:** [pool base](https://huggingface.co/datasets/br-llm-data/cutia-sft-base-pool-v1)
publicado e rotulado nos dois splits de 300 mil documentos. São **11.771.839 pares
atribuídos**, dos quais 5.863.803 em `train`. A geração SFT completa ainda depende
da escolha do checkpoint. Rótulos automáticos sem validação humana; os filtros
do gerador verificam formato e duplicatas, sem certificar veracidade factual.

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
Para verificar a instalação: `python3 tools/bootstrap.py --test`.

## Retomar o trabalho

| Objetivo | Documento |
|---|---|
| Terminar o relatório: método, métricas e limitações | [Síntese do classificador e do dataset](docs/relatorio-classificador-dataset.md) |
| Recuperar estados, ambientes e artefatos do cluster | [Retomada em outra máquina](docs/retomada.md) |
| Conferir o que foi preservado e onde | [Inventário e evidências](docs/evidence/README.md) |
| Consultar detalhes da seleção e agrupamento | [Dossiê do dataset base](docs/separacao-dataset-base.md) |
| Gerar SFT a partir do `train` rotulado | [Geração CutIA](docs/geracao-cutia.md) |
| Reproduzir a classificação ou avaliar outro checkpoint | [Rotulagem Muse](docs/rotulagem-muse.md) |
| Consultar tarefas e contratos | [Receita assigned-v1](docs/assigned-pairs.md) |

```mermaid
flowchart LR
    A[GitHub: código e síntese] --> D[Novo checkout]
    B[Hugging Face: pool com revisão fixa] --> D
    C[Backup privado: estados completos] --> D
    D --> E[plan → run → checkpoints]
    E --> F[ChatML]
    E --> G[ShareGPT]
    E --> H[Alpaca]
```

## Citação e licença

MONTEIRO, M. C. **Corpus2Instruct.** Versão 0.4.0, 2026.
[Citação](CITATION.cff) · [Créditos](CREDITS.md) ·
[MIT para o código](LICENSE) · [Licenças dos componentes](THIRD_PARTY_NOTICES.md).
