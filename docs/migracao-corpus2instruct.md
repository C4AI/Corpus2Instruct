# Migração para Corpus2Instruct 0.4.0

A 0.4.0 conclui a troca de nome: toda a implementação está no pacote
`corpus2instruct`. Este guia vale para qualquer checkout criado como
`sft-dataset-creator` ou atualizado até a 0.3.0. Aplique o commit validado
indicado na instrução da sua máquina; não refaça a refatoração localmente.

## O que muda

- O pacote `sft_dataset_creator` e o comando `sft-dataset` deixam de existir,
  sem alias. Use `corpus2instruct` (comando, `python -m corpus2instruct` e imports).
- Plugins externos registram-se nos grupos `corpus2instruct.sources`,
  `corpus2instruct.tasks`, `corpus2instruct.backends`, `corpus2instruct.evaluators`
  e `corpus2instruct.exporters`. Os grupos `sft_dataset_creator.*` não são lidos.
- `dataset-task-labeler` e `dataset-unchunker` continuam comandos independentes,
  com os mesmos nomes e pacotes.

## O que não muda

- Configurações, hashes de configuração, planos, fingerprints dos rótulos,
  verificações SHA-256, quality gate, tarefas e formatos SFT.
- O cache padrão continua `.cache/sft-dataset-creator`: o nome é histórico, mas
  entra no hash das configurações resolvidas. Caches, registros imutáveis e
  backups podem manter nomes antigos.
- Runs, bancos, checkpoints, exports, recibos e decisões do piloto não são
  reescritos.

## Caminhos gravados e o mapa local

Artefatos antigos guardam caminhos absolutos do checkout que os criou
(`database_path`, `corpus_snapshot`, `download_dir`, o `python` das réplicas do
Muse, a referência e os artefatos da decisão automática). Esses valores entram em
hashes e verificações, então continuam como estão. O código resolve, no momento
de abrir cada caminho, as raízes listadas em um mapa local ignorado pelo Git:

```json
// <checkout>/.corpus2instruct/path-map.json
{"format": "corpus2instruct/path-map-v1",
 "mappings": [{"from": "/home/usuario/sft-dataset-creator", "to": "/home/usuario/Corpus2Instruct"}]}
```

O mapa cobre configurações e caches (`cache_dir`, `download_dir`, fontes locais),
planos e snapshots (caminhos internos da run são reancorados no diretório
retomado, inclusive em cópias), referências de texto do `assigned-v1`,
checkpoints, loaders de modelo e tokenizer (também no subprocesso do backend),
o interpretador das réplicas do rotulador e o quality gate do piloto. O gate
compara a localização da referência pelo mapa, mas confere todos os SHA-256 como
antes. `CORPUS2INSTRUCT_PATH_MAP` aponta outro arquivo de mapa, se necessário.

`tools/checkout_paths.py` usa só a biblioteca padrão (Python 3.8+), então roda
antes de reconstruir os ambientes:

```bash
python3 tools/checkout_paths.py            # diagnóstico, somente leitura
python3 tools/checkout_paths.py apply      # grava ou completa o mapa
python3 tools/checkout_paths.py verify --require-old-roots-absent
```

O diagnóstico lista raízes antigas encontradas em artefatos, ambientes e links,
caminhos que não resolvem, ambientes ou lançadores presos à raiz antiga e
metadados obsoletos. Caminhos de outras máquinas que não existem aqui aparecem
como registros externos e não são mapeados. Use `--old-root` para declarar uma
raiz que a ferramenta não deduziu.

## Procedimento em um checkout existente

Faça tudo com os processos do projeto encerrados e sem iniciar execuções de
produção. `OLD` é a pasta antiga e `NEW` a final.

1. **Inventário e backup.** Fora do checkout: `git bundle create … --all`;
   cópias consistentes de cada banco SQLite pela API de backup (`sqlite3`
   `.backup` ou `Connection.backup`), com `PRAGMA integrity_check`; arquivo dos
   JSON de runs (configs, planos, manifestos, recibos); manifesto SHA-256 dos
   dados; snapshot por hardlinks de `runs/` e `outputs/`.
2. **Congele os ambientes antes de mover a pasta** (um venv pode depender de
   um Python dentro de `OLD`): `uv pip freeze --python .venv/bin/python` e o mesmo
   para `.venv-muse-glimmer`. Baixe as versões exatas, sem resolver dependências:
   `pip download --no-deps --only-binary=:all: -r lock.txt -d wheelhouse/<env>`.
   Confira que os `RECORD` das rodas coincidem com os arquivos instalados.
3. **Código.** `git fetch origin`, `git merge --ff-only <SHA>` na `main` e confira
   `git rev-parse HEAD`. O remoto é `https://github.com/C4AI/Corpus2Instruct.git`.
4. **Pasta.** Se ainda estiver em `OLD`, renomeie para `NEW` (`mv -T`). Um link
   `OLD → NEW` só pode existir durante a transição.
5. **Ambientes nos caminhos finais.** Mova os venvs antigos para o backup e
   recrie-os com um Python base fora do checkout (por exemplo o CPython 3.12
   gerenciado pelo uv em `~/.local/share/uv/python`), instalando o lock offline
   e sem resolução:

   ```bash
   uv venv --python "$PY312" .venv
   uv pip install --python .venv/bin/python --offline --no-index --no-deps \
     --find-links wheelhouse/venv -r lock-venv.txt
   uv pip install --python .venv/bin/python --no-deps --no-build-isolation \
     -e . -e tools/dataset_task_labeler -e tools/dataset_unchunker
   ```

   O ambiente do Muse segue igual, com seu próprio lock (vLLM e torch próprios) e
   apenas `-e tools/dataset_task_labeler`. Não misture os locks dos dois ambientes.
6. **Metadados obsoletos.** Remova `build/`, `*.egg-info`, `__pycache__`, um
   eventual `sft_dataset_creator/` residual e instalações editáveis de nomes
   antigos.
7. **Mapa.** `python3 tools/checkout_paths.py apply` e depois `verify`.
8. **Validação.** Suítes (`.venv/bin/python -m pytest -q` na raiz e em
   `tools/dataset_task_labeler` e `tools/dataset_unchunker`), hashes de
   configs/planos contra o inventário, fingerprints dos rótulos contra o
   `meta.fingerprints` de cada `run.db`, quality gate, torch/vLLM em cada
   ambiente e retomada de uma *cópia* de run interrompida.
9. **Link.** Com tudo aprovado, remova o link `OLD` e rode
   `python3 tools/checkout_paths.py verify --require-old-roots-absent`.

**Rollback**, até concluir a validação: restaure os venvs antigos do backup,
recrie o link `OLD → NEW` e volte o checkout ao commit anterior
(`git checkout <commit anterior>`). Os artefatos não foram alterados.

## Clone novo

Um clone de `https://github.com/C4AI/Corpus2Instruct.git` já nasce na 0.4.0 e não
precisa de mapa; siga o [README](../README.md). O mapa só é necessário quando o
checkout recebe runs ou rótulos criados em outra pasta.

## Rotulagem em andamento

Uma rotulagem iniciada antes da migração continua no checkout e nos ambientes em
que começou. Só migre depois de terminar, exportar e confirmar a publicação do
split, e de encerrar coordenador, réplicas e watchers
([guia de rotulagem](rotulagem-muse.txt)). O fingerprint dos rótulos ignora o
caminho do interpretador, então a retomada continua válida após a migração.
