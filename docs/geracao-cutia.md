# Geração CutIA

Receita `assigned-v1`, catálogo `cutia-catalog-v2`, rótulos `task-labels-v2`.
O `train` tem **300.000 documentos e 5.863.803 pares atribuídos**. O gerador
processa um candidato por par; a `reserve` fica fora desta execução.
O checkpoint gerador ainda precisa ser escolhido. O template de oito GPUs
e seus limites de contexto são provisórios, sujeitos ao hardware e ao modelo.

```mermaid
flowchart LR
    A[Recibos e manifesto do train] --> B[Configuração fixada por SHA]
    B --> C[Escolher modelo e ajustar GPUs/contexto]
    C --> D[doctor e plan]
    D --> E[run: geração local]
    E --> F[Formato e deduplicação em CPU]
    F --> G[Exports e publicação]
```

## Preparar

Siga a [instalação](retomada.md). Para iniciar uma geração nova, bastam os
metadados já incluídos no clone: `labeler.json`, o manifesto de export e o
recibo do `train`. O helper lê essas evidências, confere o manifesto remoto
no SHA do recibo e não exige repetir a rotulagem nem restaurar o backup.
A atualização da `reserve` na `main` atual não altera esse SHA.

```bash
.venv/bin/python -m pip install -e '.[hf,local]' -e tools/dataset_task_labeler
.venv/bin/python tools/prepare_cutia_generation.py \
  --labeler-work-dir docs/evidence/local/runs/cutia-sft-base-pool-v1-labels-v2 \
  --output runs/cutia-generation-v1/config.json
```

O backup completo é necessário para retomar execuções antigas com seus estados,
respostas e checkpoints; veja [retomada de uma run](retomada.md#retomar-uma-run-existente).

O helper apenas cria uma configuração e recusa sobrescrita. Substitua
`generation.model=/CAMINHO/LOCAL/DO/MODELO` pelo checkpoint escolhido, ou passe
`--local-model /caminho/checkpoint` ao helper. Ajuste paralelismo, contexto,
entrada e saída ao modelo real; o placeholder impede `plan`/`run`.
O acesso à DGX H100 prevista precisa ser confirmado na máquina de destino.

## Executar e retomar

```bash
.venv/bin/corpus2instruct doctor -c runs/cutia-generation-v1/config.json
.venv/bin/corpus2instruct plan -c runs/cutia-generation-v1/config.json \
  --run-dir runs/cutia-generation-v1/run
.venv/bin/corpus2instruct run --plan runs/cutia-generation-v1/run/plan.json
```

`doctor` sem `--smoke-models` não carrega modelos. `plan` valida toda a entrada
e deve confirmar 5.863.803 pares. `[]` gera zero pares; `null` é erro.
O total aceito pode ser menor por skips, duplicatas e erros.
Acompanhe em outro terminal com
`.venv/bin/corpus2instruct status runs/cutia-generation-v1/run --watch`.
Use `tmux` para manter a execução após desconectar. Depois de uma parada limpa:

```bash
.venv/bin/corpus2instruct run --resume runs/cutia-generation-v1/run
```

Preserve o diretório inteiro, `run.db`, WAL e checkpoints; não recrie o plano.
O template mantém respostas completas e shards de 10 mil aceitos: dimensione
disco para banco, documentos, respostas, checkpoints e exports.

## Conferir e publicar

`completed` produz `exports/` automaticamente. Confira `report.json` e
`exports/generation_info.json`. Para regenerar exports sem inferência e publicar:

```bash
.venv/bin/corpus2instruct export runs/cutia-generation-v1/run
.venv/bin/corpus2instruct publish runs/cutia-generation-v1/run
```

O destino do template é `br-llm-data/cutia-sft-v1`, privado por padrão.
`HF_ORG_TOKEN` autentica a fonte gated e a publicação. Inferência local não
usa chave nem orçamento OpenAI. Smokes de API são registros históricos.

`reasoning` e `numerical_reasoning` exigem um bloco `<think>...</think>` antes
da resposta final; as outras 23 tarefas rejeitam essas tags. A aceitação confere
contratos e duplicatas; não há juiz LLM nem certificação factual neste fluxo.
Detalhes em [tarefas e contratos](assigned-pairs.md).
