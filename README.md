# Corpus2Instruct

Framework para construir datasets de SFT em português a partir de corpora:
seleção de documentos por diversidade, classificação das tarefas aplicáveis a
cada documento e geração rastreável de pares instrução–resposta.

```mermaid
flowchart LR
    A[Corpus de origem] --> B[Seleção: famílias, temas e quase duplicatas]
    B --> C[Pool ordenado de documentos]
    C --> D[Classificação das tarefas aplicáveis]
    D --> E[Geração por par documento–tarefa]
    E --> F[Validação e exports SFT]
```

## Instalar

Python 3.11+ (recomendado: 3.12).

```bash
git clone https://github.com/C4AI/Corpus2Instruct.git
cd Corpus2Instruct
python3 tools/bootstrap.py
.venv/bin/corpus2instruct --help
```

O bootstrap instala os três comandos (gerador, rotulador e reconstrutor) em
CPU; modelos e inferência em GPU são opcionais. Para operações autenticadas no
Hugging Face ou em APIs, crie uma `.env` na raiz a partir de
[.env.example](.env.example). Verificação: `python3 tools/bootstrap.py --test`.

## Usar

| Etapa | Guia |
|---|---|
| Executar e configurar o gerador | [Execução](docs/running.md) · [Arquitetura](docs/architecture.md) |
| Selecionar o pool e classificar tarefas | [Rotulador](tools/dataset_task_labeler/README.md) · [Rotulagem com Muse](docs/rotulagem-muse.md) |
| Gerar SFT a partir de documentos rotulados | [Geração](docs/geracao-cutia.md) · [Tarefas e contratos](docs/assigned-pairs.md) |
| Retomar runs em outra máquina | [Retomada](docs/retomada.md) · [Migração 0.4.0](docs/migracao-corpus2instruct.md) |
| Gerar na DGX (Slurm + Docker), exportar e publicar | [Execução na DGX](docs/execucao-dgx.md) |

## Citação e licença

MONTEIRO, M. C. **Corpus2Instruct.** Versão 0.4.0, 2026.
[Citação](CITATION.cff) · [Créditos](CREDITS.md) ·
[MIT para o código](LICENSE) · [Licenças dos componentes](THIRD_PARTY_NOTICES.md).
