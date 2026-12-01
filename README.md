# Corpus2Instruct

Do corpus a instruções SFT, com geração local, rastreabilidade e retomada.

![Pipeline do Corpus2Instruct](docs/assets/pipeline.svg)

25 tarefas; um candidato por par documento–tarefa. `reasoning` e
`numerical_reasoning` usam `<think>...</think>` antes da resposta final.
A validação verifica formato e duplicatas; não certifica veracidade factual.

## Executar

Python 3.11+ e GPUs compatíveis com vLLM. Instale e copie a configuração:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[hf,local]'
cp configs/cutia-sft-v1.local.example.json config.json
```

Em `config.json`, ajuste a fonte rotulada (`id`, `text`, `sft_applicable_tasks`),
o caminho do modelo local e os parâmetros de GPUs/contexto. Então execute:

```bash
.venv/bin/corpus2instruct doctor -c config.json
.venv/bin/corpus2instruct plan -c config.json --run-dir runs/geracao
.venv/bin/corpus2instruct run --plan runs/geracao/plan.json
```

Retomar: `.venv/bin/corpus2instruct run --resume runs/geracao`.
Os exports ficam em `runs/geracao/exports/`.

![Os mesmos exemplos nos três formatos SFT](docs/assets/exports.svg)

[Fluxo CutIA e preparação dos rótulos](docs/geracao-cutia.txt) ·
[Tarefas e contratos](docs/assigned-pairs.md) ·
[Rotulagem](tools/dataset_task_labeler/README.md) ·
[Migração e compatibilidade](docs/migracao-corpus2instruct.md)

## Citação e créditos

**MONTEIRO, M. C. Corpus2Instruct. Versão 0.3.0, 2026.**
[Citação estruturada](CITATION.cff) ·
[ORCID](https://orcid.org/0009-0009-4542-6236) ·
[Lattes](https://lattes.cnpq.br/3420386831460864) · [Créditos](CREDITS.md)

## Licença

[MIT](LICENSE) para o código. Modelos, corpora e dependências conservam suas
próprias licenças; veja [os avisos de terceiros](THIRD_PARTY_NOTICES.md).
