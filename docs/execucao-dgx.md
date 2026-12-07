# Execução na DGX (Slurm + Docker)

Na DGX H100 do grupo (8 × H100 80 GB, NVLink), a geração roda como um array do
Slurm. Cada tarefa do array é uma **réplica**: um processo do Corpus2Instruct com
o seu próprio motor vLLM, responsável por uma fatia dos documentos
(`ordinal % réplicas`). Todo o Python roda em container; os jobs não instalam
nada no host.

O motor é dimensionado **no nó que executa**, não no plano. O plano fixa a
janela de contexto, que decide o conteúdo dos prompts. O host decide
paralelismo, `max_num_seqs` e memória, que só mudam a velocidade. Por isso o
mesmo plano roda em qualquer máquina, e uma retomada com outro layout de motor
produz os mesmos exemplos.

## Pré-requisitos

- Acesso ao Slurm, partição `dgx`. Jobs só de CPU também vão para ela.
- Docker no nó de computação. As imagens são construídas lá mesmo, na primeira
  vez em que um job precisa delas.
- `HF_TOKEN` em `~/.secrets/tokens`, para o pool, os modelos fechados e a publicação.
- Uma base rotulada com `sft_applicable_tasks` (contrato `task-labels-v2`),
  dentro do projeto ou num caminho legível pelo host.

## Configuração

```bash
cp config.env.template config.env   # gitignored; ajuste só o que difere
```

| Variável | Papel |
|---|---|
| `SFT_MAX_GPUS` | Teto de GPUs ao mesmo tempo (a cota do turno; hoje 8) |
| `SFT_GPUS_PER_REPLICA` | GPUs de cada réplica: 1 para modelos que cabem numa H100, 4 ou 8 para os grandes |
| `SFT_TP_SIZE`, `SFT_DP_SIZE`, `SFT_EXPERT_PARALLEL` | Layout do motor dentro da réplica (ver abaixo) |
| `SFT_MAX_NUM_SEQS` | Requisições simultâneas **por rank de DP** |
| `SFT_GPU_MEMORY_UTILIZATION`, `SFT_KV_CACHE_DTYPE`, `SFT_MAX_NUM_BATCHED_TOKENS` | Só para fixar contra o dimensionamento automático |
| `SFT_MAX_CUDAGRAPH_CAPTURE_SIZE` | Maior CUDA graph capturado, em tokens. Com DP, também o tamanho do passo (ver abaixo) |
| `SFT_SCHEDULER_BATCH_SIZE` | Slots por ciclo de cada réplica (CutIA: 524.288) |
| `SFT_SCHEDULING_POLICY` | `priority` (padrão: documentos mais antigos primeiro) ou `fcfs` |
| `SFT_FINALIZE_EXPORT` | `auto` (padrão: exporta só quando a run terminou), `1` sempre, `0` nunca |
| `SFT_ENGINE_STATS_INTERVAL` | Segundos entre as linhas de vazão, KV e cache de prefixo do vLLM no log (padrão 60; 0 desliga) |
| `SFT_LAZY_PREPARATION` | `0` volta a preparar o ciclo inteiro antes de gerar |
| `SFT_MODEL_CACHE` | Pesos e cache de compilação no NVMe (`/output/$USER/...`), preservados entre jobs |
| `SFT_NFS_RUN_ROOT` | Onde ficam planos e runs (`runs/`) |

Parâmetros escritos em `generation.params` na configuração JSON valem mais que
as variáveis `SFT_*`, e estas valem mais que o dimensionamento automático. Para
deixar o layout com o host, não ponha `tensor_parallel_size` nem
`max_num_seqs` no JSON. No `config.env`, escreva as variáveis do motor como
`SFT_TP_SIZE="${SFT_TP_SIZE:-1}"`: o arquivo é lido depois do ambiente, e uma
atribuição simples apagaria o valor exportado para uma submissão.

### Modelos MoE grandes: DP + EP numa réplica de 8 GPUs

Para o Qwen3-235B-A22B FP8, o layout mais rápido medido é **DP8 com
paralelismo de especialistas** (`SFT_TP_SIZE=1 SFT_DP_SIZE=8
SFT_EXPERT_PARALLEL=1`, 192 sequências por rank). Cada GPU tem a atenção
inteira e 1/8 dos especialistas, e atende as suas próprias sequências. Duas
réplicas TP4 independentes, ao contrário, deixam 55 GiB de pesos em cada GPU e
pouco KV cache.

Medição no perfil `think` da run CutIA (02/12/2026; por requisição, 2.049
tokens de entrada, 77 % em cache, e 481 de saída):

| DP8 + EP, 192 sequências por rank | Tokens por passo | KV por rank | Geração (8 GPUs) |
|---|---|---|---|
| Passo de 4.096 tokens | 4.096 | 293 mil tokens | 10,1 mil tokens/s |
| Passo do tamanho do maior CUDA graph | 384 | 352 mil tokens | 13,1 mil tokens/s |

Na run inteira, a média ficou abaixo disso. O primeiro bloco fez ~14,5 pares
aceitos por segundo, porque o motor estava meio vazio (ver *Manter o motor
cheio*). Depois das correções foram 20,5 por segundo. Os 5,86 milhões de pares
levaram ~4,5 dias (02/12 a 07/12/2026), contando as ~9 h da cauda final, em que
os poucos documentos restantes não enchem o motor.

**O passo não pode passar do maior CUDA graph.** Os ranks de DP executam cada
passo juntos, porque em toda camada MoE trocam tokens entre si. O vLLM
sincroniza o modo de CUDA graph pelo mínimo entre os ranks
(`vllm/v1/worker/dp_utils.py`): basta um rank montar um passo maior que o
maior graph capturado para os oito executarem aquele passo sem graphs, kernel
por kernel. Com 4.096 tokens por passo, quase sempre algum rank tinha um pedaço
de prefill grande, e cada passo levava ~150 ms. Por isso, com DP > 1, o tamanho
do passo é igual ao do maior graph: 2 tokens por sequência em execução (o
token de decode e o mesmo tanto de prefill), até 512, como o próprio vLLM
dimensiona os graphs. `SFT_MAX_CUDAGRAPH_CAPTURE_SIZE` muda os dois juntos, e
um `SFT_MAX_NUM_BATCHED_TOKENS` acima do graph gera um aviso no plano do motor.
Um passo maior que o necessário também não ajuda: cada rank é completado até o
maior passo entre eles.

**Onde está o limite agora.** Com o passo em graph, o tempo é da GPU: o
processo do motor passa 97 % do tempo esperando o worker (py-spy), e o worker
espera a fila da GPU. Pela conta de bytes e FLOPs, o passo de ~110 ms se divide
em partes da mesma ordem entre a atenção de decode (cada sequência relê o KV de
~2,3 mil tokens de contexto), os especialistas, as projeções da atenção e a
troca de tokens entre as GPUs. O KV já é FP8: com `SFT_KV_CACHE_DTYPE` vazio, o
dimensionamento escolhe FP8 em GPUs que o suportam (H100), e todas as runs do
CutIA com o Qwen3-235B foram geradas assim.

**Manter o motor cheio.** Os 13,1 mil tokens/s valem com 192 sequências por
rank. No primeiro bloco de 48 h do CutIA (job 14284) a média foi 130, e a
geração média, ~10 mil tokens/s: 31 % da capacidade ficou ociosa, em duas
partes quase iguais.

- *Cauda de rodada (12 %).* No fim de cada rodada o motor esvazia esperando as
  respostas mais longas (até 10 mil tokens) e depois leva minutos para encher.
  Rodadas de 524.288 pares (`SFT_SCHEDULER_BATCH_SIZE`) tornam isso raro.
- *KV cheio com fila (12,5 %).* A fila do vLLM admite por ordem e para no
  primeiro pedido que não cabe. Por ordem de chegada, um documento novo de 12
  mil tokens no início da fila segurava as tarefas irmãs, cujo prefixo já
  estava no cache: o rank caía para ~25 sequências com 160 esperando. O motor
  agora usa a política de prioridade (`SFT_SCHEDULING_POLICY`, padrão
  `priority`; `fcfs` volta ao comportamento antigo), e cada pedido leva a
  ordem em que o seu documento chegou: documentos mais antigos primeiro. Só a
  ordem muda, não as saídas.

Com EP, cada motor usa um diretório próprio para o cache de autotune do
FlashInfer (`VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR`, num temporário do container).
Com o cache compartilhado, o vLLM 0.29 trava na segunda partida com a mesma
configuração: o rank 0 acha no cache os formatos que ele mesmo afinou e pula o
autotune, e os outros ranks, com formatos de MoE diferentes, ficam esperando
por ele na média coletiva dos tempos. Afinar de novo leva ~3 s.

Cada rank de DP tem o seu próprio cache de prefixo. O backend manda todas as
tarefas de um documento para o rank que recebeu a primeira, e cada documento
novo para o rank com menos requisições em andamento; assim o prefill do
documento continua compartilhado entre as suas ~20 tarefas.

### Ciclos

Cada réplica trabalha em ciclos de `SFT_SCHEDULER_BATCH_SIZE` slots. As
requisições são preparadas pela thread que alimenta o motor, à medida que ele
as aceita, e os candidatos são avaliados enquanto o ciclo ainda gera. Antes,
o ciclo inteiro era preparado antes de gerar e avaliado depois, com as GPUs
paradas nos dois intervalos (≈ 8 % do tempo na run CutIA de 02/12/2026). Resta
a cauda do ciclo, quando as últimas requisições terminam sem novas entrando.
Ciclos grandes a diluem; no CutIA, 524.288 slots.

## Execução

```bash
# 1. Depois de mudar o código: reconstruir as imagens. O job confere que a
#    imagem nova carrega o código atual.
sbatch slurm/build_image.sbatch        # CUDA
sbatch slurm/build_image.sbatch cpu    # CPU (planejar, exportar, testes)

# 2. Baixar os pesos antes, num job só de CPU. Sem isso, o download acontece
#    dentro do job de geração, com as GPUs alocadas e paradas.
sbatch slurm/download_model.sbatch Qwen/Qwen3-235B-A22B-Instruct-2507-FP8

# 3. Planejar (CPU). O plano fica em runs/NOME.
sbatch slurm/plan.sbatch validation/configs/cutia-qwen235b-think-v1.json cutia-qwen235b-think-v1

# 4. Gerar. Uma réplica de 8 GPUs em DP8 + EP, em blocos de 2 dias; cada bloco
#    espera o finalize do anterior (--after), que devolve o estado ao NFS.
SFT_TP_SIZE=1 SFT_DP_SIZE=8 SFT_EXPERT_PARALLEL=1 SFT_MAX_NUM_SEQS=192 \
    slurm/submit_generate.sh cutia-qwen235b-think-v1 --replicas 1 --gpus-per-replica 8 --cpus 64 --mem 256G

# Modelos que cabem numa GPU: 8 réplicas de 1 GPU.
slurm/submit_generate.sh NOME --replicas 8
slurm/submit_generate.sh NOME --replicas 8 --after-ok 14130   # esperar outro job
```

O finalize só exporta quando a run termina `completed`. Uma run que termina
`partial` precisa de export separado. Isso acontece quando sobram slots
esgotados, ou seja, pares cujas `max_attempts_per_slot` tentativas foram todas
reprovadas. O export separado é este:

```bash
# 5. Exportar uma run que já está no NFS (CPU). Copia só o run.db para o NVMe,
#    gera os exports lá e devolve apenas exports/, substituindo a versão anterior.
sbatch slurm/export.sbatch NOME

# 6. Publicar no Hugging Face (Parquet, uma config por formato). O repositório é
#    criado público e com acesso controlado manual; o controle de acesso é
#    conferido no Hub antes do envio. Reenviar o job continua o envio.
sbatch slurm/publish_hf.sbatch NOME br-llm-data/NOME-DO-DATASET docs/cards/NOME.md
```

A publicação roda na imagem CUDA. O OpenSSL 3.0 dela não é afetado pelo buraco
negro de PMTU da rede do cluster, que trava o handshake TLS do OpenSSL ≥ 3.5.

As variáveis `SFT_*` exportadas no shell chegam ao container: o `sbatch` leva o
ambiente, e o `generate.sbatch` repassa cada uma com o valor explícito.

**Acompanhar.** `squeue -u $USER`. O `logs/sft-generate_<array>_<tarefa>.out`
traz o plano do motor (`engine: tp=… max_num_seqs=…`), o tamanho do KV cache
e, a cada `SFT_ENGINE_STATS_INTERVAL` segundos, uma linha por rank com vazão de
prompt e geração, requisições em andamento, uso do KV e acerto do cache de
prefixo.

**Interromper e retomar.** `scancel` no array manda TERM às réplicas, que
fecham as tentativas em andamento; se o container não parar em
`SFT_TERM_GRACE_SECONDS` (padrão 20), o job o mata, para não deixar GPUs
presas. O finalize roda mesmo assim e devolve o estado ao NFS. Para retomar,
rode de novo `slurm/submit_generate.sh NOME`: os slots aceitos ou esgotados
ficam como estão, os candidatos gerados e ainda não avaliados são avaliados
antes de qualquer chamada nova, e só os pendentes voltam à fila. O layout do
motor pode mudar entre blocos.

**Por que o NVMe.** O `run.db` é um SQLite em modo WAL, compartilhado pelas
réplicas, e precisa de memória compartilhada que o NFS não oferece. Além disso,
o NFS tem `root_squash`. A run é copiada uma vez para `/output/$USER`, todas as
réplicas gravam nessa cópia, e só o finalize copia de volta, depois de fazer
checkpoint do WAL e conferir a integridade do banco.

## Estrutura de saída

```text
runs/NOME/
  plan.json, config.resolved.json, manifest.json
  run.db                      slots, tentativas, eventos (inclui engine_plan por réplica)
  report.json                 relatório da run (com réplicas, report.shard-NNN.json por fatia)
  progress.json               progresso (com réplicas, progress.shard-NNN.json)
  checkpoints/                aceitos gravados durante a run
  exports/messages|prompt_completion|alpaca/train.jsonl
```

Uma réplica termina `completed` quando todos os slots da sua fatia foram
aceitos ou pulados. Se algum se esgotou sem ser aceito, termina `partial`. Com
réplicas, o status da run inteira é o do conjunto dos relatórios.

## Integração com o pipeline

A entrada é a base rotulada pelo `tools/dataset_task_labeler` (pool
`br-llm-data/cutia-sft-base-pool-v1`, com o commit dos rótulos). A saída são os
exports de `runs/NOME/exports/`, publicados no fim da fase por
`slurm/publish_hf.sbatch`. O card de cada publicação fica em `docs/cards/`. O
CutIA está em `br-llm-data/cutia-sft-qwen235b-think-v1`. A bateria de
validação em hardware real está em [`validation/README.md`](../validation/README.md).
Rode-a depois de mudar `hardware.py`, `runtime_engine.py`, os scripts do Slurm
ou a versão do vLLM.
