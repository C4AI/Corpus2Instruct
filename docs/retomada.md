# Retomar em outra máquina

Git e Python 3.11+ (recomendado: 3.12) bastam para instalar os três comandos,
consultar os artefatos publicados e trabalhar no relatório. Na raiz do clone:

```bash
git clone https://github.com/C4AI/Corpus2Instruct.git
cd Corpus2Instruct
python3 tools/bootstrap.py
.venv/bin/python -m corpus2instruct --help
```

O bootstrap instala gerador, rotulador e reconstrutor; não baixa corpora,
pesos de modelos, CUDA ou vLLM. No Windows, use `python` e
`.venv\Scripts\python.exe` no lugar de `python3` e `.venv/bin/python`.
Se o Linux não oferecer `venv`, instale o pacote `python3-venv` da distribuição.
Restaure a `.env` guardada em local seguro quando precisar acessar o Hub/API;
[.env.example](../.env.example) lista as variáveis usadas.
Na cópia restaurada, ajuste caminhos de cache que apontem para o host antigo.
Revise caminhos de cache como `HF_HOME` se estiverem na `.env` antiga.

Para verificar as três suítes sem GPUs nem chamadas pagas:

```bash
python3 tools/bootstrap.py --test
```

Esse modo também instala PyTorch CPU, necessário para os testes de agrupamento.
A integração contínua executa o mesmo comando em Python 3.11 e 3.12 no Linux.
O limite de Pydantic conserva os JSON Schemas dos prompts revisados;
atualizações devem conferir os snapshots antes de ampliar esse limite.
Verificação em ambiente CPU novo (03/12/2026, Python 3.12): **781 testes
aprovados** (580 + 192 + 9), um teste GPU excluído e `pip check` aprovado.

```mermaid
flowchart LR
    A[Clone do GitHub] --> B[Bootstrap CPU]
    B --> C[Relatório e evidências]
    B --> D[Dados publicados no Hugging Face]
    B --> E[Ambiente GPU opcional]
    F[Backup de runs] --> G[Mapa de caminhos]
    G --> E
```

## Dados e execução

O corpus é [br-llm-data/cutia-sft-base-pool-v1](https://huggingface.co/datasets/br-llm-data/cutia-sft-base-pool-v1).
Use as revisões e os splits registrados nas evidências do relatório; acesso
gated exige autorização no Hub e token. O clone guarda código e documentação;
os dados grandes são recuperados do Hub ou do backup remoto descrito abaixo.
O relatório e suas evidências compactas já estão no clone.
Para recuperar somente os insumos históricos do relatório (4,33 MB), use
`.venv/bin/python tools/download_backup.py --report-supplement`; o arquivo fica
em `tmp/cluster-backup/report-supplement.tar.zst` ([manifesto](evidence/report-supplement.json)).

Para geração local em NVIDIA/Linux, instale o extra no ambiente principal:

```bash
.venv/bin/python -m pip install -e '.[local]'
```

Para reproduzir os workers validados com vLLM 0.20, use a versão exata
`vllm==0.20.0` e os registros de dependências preservados. A rotulagem Muse
Glimmer usa outro ambiente: vLLM 0.28.0, conforme o
[guia do rotulador](../tools/dataset_task_labeler/README.md).

```bash
python3 -m venv .venv-muse-glimmer
.venv-muse-glimmer/bin/python -m pip install 'vllm==0.28.0' -e tools/dataset_task_labeler
```

Ajuste GPUs, memória e caminho do modelo à nova máquina antes do `doctor`;
o [exemplo de configuração](../configs/cutia-sft-v1.local.example.json) conserva
o campo do modelo pendente até essa escolha. Os perfis de produção registram
quatro GPUs e precisam ser adaptados para outra topologia.

## Retomar uma run existente

O [manifesto do backup](evidence/cluster-backup.json) fixa revisão, tamanho e
SHA-256 do arquivo privado
[`snapshot.tar.zst`](https://huggingface.co/datasets/costadev00/corpus2instruct-cluster-backup-2026-12-03).
São 28,31 GB de download e cerca de 45,64 GB extraídos: reserve **85 GB livres**,
além do espaço para novos ambientes e modelos. Com acesso à conta do backup:

```bash
.venv/bin/python tools/download_backup.py
mkdir ../corpus2instruct-staging
tar --use-compress-program=unzstd -xf tmp/cluster-backup/snapshot.tar.zst -C ../corpus2instruct-staging
mv ../corpus2instruct-staging/Corpus2Instruct/runs ../corpus2instruct-staging/Corpus2Instruct/outputs .
mkdir -p .cache
mv ../corpus2instruct-staging/Corpus2Instruct/.cache/dataset_unchunker ../corpus2instruct-staging/Corpus2Instruct/.cache/hf-upload .cache/
```

A extração exige `zstd` e um diretório de staging vazio. O script lê somente
`HF_ORG_TOKEN` da `.env`, usa a revisão fixada e confere tamanho e SHA-256 antes
da extração. O staging também contém o backup da migração, wheelhouse, locks,
mapas antigos e patches dos ambientes; veja o [índice de evidências](evidence/README.md).
Os comandos pressupõem um clone sem `runs/`, `outputs/` ou os caches restaurados.
Mantenha staging e clone no mesmo volume: mover preserva hardlinks e evita duplicar dados.
Conserve esses arquivos ali para consulta. Crie um mapa novo no clone; não
copie o `path-map.json` antigo sobre ele.

Restaure a run completa, incluindo SQLite, checkpoints, planos, configurações e
arquivos referenciados. O banco sozinho não contém todo o estado.
Recrie os ambientes na máquina de destino; diretórios `.venv*` não são portáveis.
Para caminhos absolutos gravados no cluster, quando o clone tiver outra raiz:

```bash
python3 tools/checkout_paths.py
python3 tools/checkout_paths.py apply --old-root /home/matheuscm/Corpus2Instruct
python3 tools/checkout_paths.py verify --require-old-roots-absent
.venv/bin/python -m corpus2instruct run --resume runs/NOME-DA-RUN
```

O diagnóstico lista outras raízes históricas que também podem precisar de mapa.
Detalhes de integridade e retomada estão no [guia de migração](migracao-corpus2instruct.md).
