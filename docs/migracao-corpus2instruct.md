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
(`database_path`, `corpus_snapshot`, `run_root`, `download_dir`, o `python` das
réplicas do Muse, as predições do piloto, a referência e os artefatos da decisão
automática). Esses valores entram em hashes e verificações, então continuam como
estão. O código resolve, no momento de abrir cada caminho, as raízes listadas em
um mapa local ignorado pelo Git:

```json
// <checkout>/.corpus2instruct/path-map.json
{"format": "corpus2instruct/path-map-v1",
 "mappings": [{"from": "/home/usuario/sft-dataset-creator", "to": "/home/usuario/Corpus2Instruct"}],
 "ignored": []}
```

O mapa cobre configurações e caches (`run_root`, `cache_dir`, `download_dir`,
fontes locais), planos e snapshots (caminhos internos da run são reancorados no
diretório retomado, inclusive em cópias), referências de texto do `assigned-v1`,
checkpoints, loaders de modelo e tokenizer (também no subprocesso do backend),
o interpretador das réplicas do rotulador, as predições do piloto e o quality
gate. O gate compara a localização da referência pelo mapa, mas confere todos os
SHA-256 como antes. `CORPUS2INSTRUCT_PATH_MAP` aponta outro arquivo de mapa.

`tools/checkout_paths.py` usa só a biblioteca padrão (Python 3.8+), então roda
antes de reconstruir os ambientes:

```bash
python3 tools/checkout_paths.py                          # diagnóstico: só leitura, sai com 0
python3 tools/checkout_paths.py apply --old-root RAIZ    # mapeia RAIZ para este checkout
python3 tools/checkout_paths.py apply --ignore-root RAIZ # registra que RAIZ não deve ser mapeada
python3 tools/checkout_paths.py verify --require-old-roots-absent
```

O diagnóstico só relata: propostas, a origem e os arquivos de exemplo de cada uma
e o que falta resolver. Pendências antes da migração são esperadas. Uma raiz pode
vir deste checkout (um link para ele, seus ambientes) ou apenas de registros de
runs, que podem ser de outro host cujas runs foram copiadas para cá. Revise cada
proposta e decida explicitamente: `apply` só grava as raízes passadas em
`--old-root` ou `--ignore-root` e recusa raízes que contenham o checkout ou
estejam dentro dele. `verify` usa apenas as decisões gravadas e sai com 1
enquanto houver raiz sem decisão, caminho mapeado inexistente, ambiente preso a
uma raiz antiga ou metadado obsoleto.

## Verificações da migração

`tools/migration_checks.py` registra e compara o que deve se manter:

```bash
python3 tools/migration_checks.py data-manifest --out antes.json --size-only .cache
python3 tools/migration_checks.py data-compare antes.json depois.json
python3 tools/migration_checks.py env-compare VENV_ANTIGO VENV_NOVO
<python do ambiente> tools/migration_checks.py identities --out ids.json
python3 tools/migration_checks.py identities-compare ids-antes.json ids-depois.json
.venv/bin/python tools/migration_checks.py resume-copy runs/RUN /tmp/copia-RUN
```

- `data-manifest` registra só arquivos não versionados (runs, exports, caches,
  configs locais), os artefatos que devem continuar idênticos. Arquivos
  versionados mudam com o commit e são conferidos pelo Git. `.env*` entra só por
  tamanho e data. Links simbólicos entram com o destino; links de diretório são
  percorridos e o mesmo diretório é inventariado por cada caminho lógico que o
  alcança (um ciclo só é cortado quando o link volta a um diretório ancestral);
  links de arquivo que saem do checkout têm o conteúdo hasheado.
  `data-compare` reprova artefato alterado ou removido, link alterado ou
  removido e qualquer arquivo ou link novo em `runs/` ou `outputs/`.
- `env-compare` calcula o hash dos bytes de cada arquivo instalado (não só do
  `RECORD`), aponta arquivos que divergem do próprio `RECORD` no ambiente antigo
  (patches locais, que precisam continuar iguais no novo) e arquivos sem dono.
  Lançadores de `bin/` regenerados aparecem à parte.
- `identities` funciona antes da migração (com `sft_dataset_creator`) e depois
  (com `corpus2instruct`); `identities-compare` exige hashes, identidades dos
  bancos, fingerprints e resultado do gate iguais, e que as fingerprints gravadas
  em cada banco do rotulador coincidam com a configuração atual.
- `resume-copy` retoma uma cópia com backend falso em processo e exige que nada
  finalizado seja refeito ou duplicado. Só aceita runs com backend `fake`,
  `vllm_local` ou `openai_compatible`; runs `openai_api` (online ou Batch) são
  recusadas antes de copiar qualquer arquivo, e clientes remotos ficam
  bloqueados durante a execução.

## Procedimento em um checkout existente

Faça tudo com os processos do projeto encerrados e sem iniciar execuções de
produção. `OLD` é a pasta antiga e `NEW` a final. Use as ferramentas do commit
validado antes de atualizar o checkout com `git show <SHA>:tools/<arquivo>`.

1. **Inventário e backup.** Fora do checkout: `git bundle create … --all`;
   cópias consistentes de cada banco SQLite pela API de backup, com
   `PRAGMA integrity_check`; arquivo dos JSON de runs (configs, planos,
   manifestos, recibos); `data-manifest` e `identities` de antes; snapshot por
   hardlinks de `runs/` e `outputs/`.
2. **Congele os ambientes antes de mover a pasta** (um venv pode depender de
   um Python dentro de `OLD`): `uv pip freeze --python .venv/bin/python` e o mesmo
   para `.venv-muse-glimmer`. Baixe as versões exatas, sem resolver dependências:
   `pip download --no-deps --only-binary=:all: -r lock.txt -d wheelhouse/<env>`.
3. **Código.** `git fetch origin`, `git merge --ff-only <SHA>` na `main` e confira
   `git rev-parse HEAD`. O remoto é `https://github.com/C4AI/Corpus2Instruct.git`.
4. **Pasta.** Se ainda estiver em `OLD`, renomeie para `NEW` (`mv -T`). Um link
   `OLD → NEW` só pode existir durante a transição. Caminhos guardados em
   variáveis do shell (por exemplo o diretório de uma run) devem ser recalculados
   sob `NEW`.
5. **Ambientes nos caminhos finais.** Mova os venvs antigos para o backup e
   recrie-os com um Python base fora do checkout (por exemplo o CPython 3.12
   gerenciado pelo uv em `~/.local/share/uv/python`), instalando o lock offline
   e sem resolução:

   ```bash
   uv venv --python "$PY312" .venv
   uv pip install --python .venv/bin/python --offline --no-index --no-deps \
     --find-links wheelhouse/venv -r lock-venv.txt
   uv pip install --python .venv/bin/python --offline --no-index --no-deps --no-build-isolation \
     -e . -e tools/dataset_task_labeler -e tools/dataset_unchunker
   ```

   O ambiente do Muse segue igual, com seu próprio lock (vLLM e torch próprios) e
   apenas `-e tools/dataset_task_labeler`. Não misture os locks. Rode
   `env-compare`: um arquivo que dois pacotes instalam no mesmo caminho pode
   ficar com os bytes do outro pacote; restaure os bytes antigos (apague o
   arquivo antes de copiar, para não alterar um hardlink do cache do uv).
6. **Metadados obsoletos.** Remova `build/`, `*.egg-info`, `__pycache__`, um
   eventual `sft_dataset_creator/` residual e instalações editáveis de nomes
   antigos.
7. **Mapa.** `python3 tools/checkout_paths.py`, revise as propostas, decida com
   `apply --old-root`/`--ignore-root` e rode `verify`.
8. **Validação.** Suítes (`.venv/bin/python -m pytest -q` na raiz e em
   `tools/dataset_task_labeler` e `tools/dataset_unchunker`), `identities-compare`,
   `env-compare` dos dois ambientes, quality gate, torch/vLLM em cada ambiente,
   `resume-copy` de uma run interrompida e `data-compare` no fim.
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
