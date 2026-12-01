# Migração para Corpus2Instruct

O repositório passa a ser `C4AI/Corpus2Instruct` e a CLI principal,
`corpus2instruct`. O alias `sft-dataset`, os imports `sft_dataset_creator` e
`dataset_task_labeler` e os diretórios das runs continuam compatíveis.
Os repositórios dos datasets no Hugging Face mantêm seus nomes.

## Checkout local existente

Com a execução local encerrada, atualize o remoto e o código:

```bash
cd /home/matheuscm/sft-dataset-creator
git remote set-url origin https://github.com/C4AI/Corpus2Instruct.git
git pull --ff-only
```

Após encerrar os processos locais e conferir que o novo destino não existe,
renomeie a pasta e preserve um link no caminho antigo:

```bash
cd /home/matheuscm
mv -T -- sft-dataset-creator Corpus2Instruct
ln -s /home/matheuscm/Corpus2Instruct /home/matheuscm/sft-dataset-creator
cd Corpus2Instruct
```

Mantenha esse link: `.venv`, `.venv-muse-glimmer`, `.python` e instalações
editáveis podem guardar caminhos absolutos antigos. Sem o link, será necessário
reconstruir os ambientes e reinstalar os pacotes no novo caminho.

Atualize apenas a instalação do framework, preservando as dependências existentes:

```bash
.venv/bin/python -m pip uninstall -y sft-dataset-creator
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/corpus2instruct --help
```

Se restar `sft_dataset_creator.egg-info` na raiz após a desinstalação, remova
esse metadado gerado antigo; ele pode duplicar a descoberta dos plugins.

Não reinstale vLLM nem baixe novamente modelos ou runs para essa mudança.
Um clone novo de `https://github.com/C4AI/Corpus2Instruct.git` já cria a pasta nova;
nesse caso, siga a instalação do [README](../README.md), sem o link de compatibilidade.

## RTX 5000: rotulagem da `reserve` em execução

1. Mantenha o processo e o checkout atuais até terminar a rotulagem. A mudança
   de nome no GitHub não altera os arquivos locais nem a execução já iniciada.
2. Durante a execução, não faça `git pull`, reinstalação de pacotes ou mudança
   física da pasta. Preserve banco, arquivos WAL, configurações, logs e modelos.
3. Depois de terminar, confira o estado completo e faça um backup consistente
   da run. Exporte e confirme a publicação da `reserve` pelo fluxo por split,
   preservando o `train` já publicado; veja o [guia de rotulagem](rotulagem-muse.txt).
4. Aplique a atualização do remoto, da pasta e do pacote dos blocos anteriores,
   usando o caminho real desse checkout. A CLI `dataset-task-labeler` mantém seu nome.

Alterar somente `git remote set-url origin ...` não atualiza o checkout nem
reinicia o processo; é possível deixar até essa mudança para depois da run.
