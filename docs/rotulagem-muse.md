# Rotulagem do pool com Muse

Estado conferido em **03/12/2026**: `train` e `reserve` publicados e rotulados,
300 mil documentos por split. A execução local concluída é
`runs/cutia-sft-base-pool-v1-labels-v2`: Muse FP8 da RedHat com revisão Gemma.
Os recibos, estado e resultados estão no [backup privado](retomada.md).
As métricas e revisões estão na [síntese do relatório](relatorio-classificador-dataset.md).

```mermaid
flowchart TD
    A[Documento: título e texto] --> B[Muse: 25 decisões]
    B --> C{Incerteza ou contexto longo?}
    C -->|Sim| D[Revisão Gemma]
    C -->|Não| E[Lista canônica de tarefas]
    D --> E
    E --> F[SQLite e auditoria]
    F --> G[Export e publicação por split]
```

## Resultado existente e nova configuração

| Item | Execução local do train concluída | Perfil para nova execução |
|---|---|---|
| Principal | `RedHatAI/Muse-Glimmer-30B-FP8-block` | `meta-models/Muse-Glimmer-30B`, BF16 |
| Revisão principal | `024ba7df2e23285cdb72616eb624c5b514ebceb1` | `1297fd7dfeac4598948a5d15886968435c81c2b7` |
| Diretório | `runs/cutia-sft-base-pool-v1-labels-v2` | `runs/cutia-sft-base-pool-v1-labels-v2-meta` |
| Ambiente principal | `.venv-muse-glimmer`, vLLM 0.28.0 | mesmo ambiente separado |
| Revisor | Gemma 4 31B QAT, `.venv`, vLLM 0.20.0 | mesmo revisor |

Um `labeler.json` existente conserva seu checkpoint, mesmo com `--profile`.
Use outro diretório para trocar modelo. O perfil fixa a base sem rótulos na
revisão `c493037939378c2f232b344e1c6b510f44b84aa1` e avalia apenas `train`;
`reserve` fica fora do escopo. A `reserve` atual foi rotulada separadamente,
em outra máquina com Muse TP=2 e Gemma TP=2.

O piloto v1 avaliou RedHat FP8: precisão 0,956 e recall 0,909 contra referência
automática, sem validação humana. Não valida a taxonomia v2 nem o checkpoint
Meta. `--skip-quality-gate` dispensa explicitamente essa aprovação;
`validation_kind=unvalidated` e `human_validated=false` continuam registrados.
Para exigir aprovação, avalie um novo piloto para a identidade exata da execução.

## Iniciar outra execução

Após [instalar os ambientes GPU](retomada.md), execute na raiz:

```bash
W=runs/cutia-sft-base-pool-v1-labels-v2-meta
.venv/bin/dataset-task-labeler doctor --profile cutia-sft-base-pool-v1 --work-dir "$W"
.venv/bin/dataset-task-labeler run --work-dir "$W" --skip-quality-gate
```

`doctor` prepara configuração e verifica ambiente, sem iniciar modelos.
São quatro GPUs: principal TP=4, depois revisão Gemma com 2×TP=2; as fases
reutilizam as GPUs sequencialmente. Não use `--pool` nem o perfil Carolina
nesse diretório. Verifique que modelos fixados estão no cache: workers rodam
offline. A vazão de Meta BF16 ainda não foi medida.

## Acompanhar, parar e retomar

```bash
.venv/bin/dataset-task-labeler status --work-dir "$W" --watch
tail -f "$W/logs/run.log"
```

Use terminais separados. `tmux` mantém a execução após desconexão:
Ctrl-B, D apenas desconecta; Ctrl-C no coordenador solicita parada.
SIGINT, SIGTERM e SIGHUP gravam o estado e o motivo. Aguarde a saída antes
de repetir `run` no mesmo diretório. Não apague `run.db` ou seu WAL.
`--retry-errors` serve para falhas técnicas corrigidas, não para interrupção.
Sucesso: `completed`, 300.000/300.000 finalizados, sem revisão, contexto longo
ou falhas pendentes. Mudanças de modelo, prompt ou taxonomia alteram os fingerprints.

## Publicação

Para publicar somente o split desta máquina, preservando o outro:

```bash
.venv/bin/dataset-task-labeler watch-publish --work-dir "$W" --split train \
  --branch main --repo-id br-llm-data/cutia-sft-base-pool-v1 \
  --repo-id costadev00/cutia-sft-base-pool-v1
```

Use `HF_ORG_TOKEN` em ambiente/`.env`. O observador só termina como `published`
após validar o commit remoto; recibos ficam em `publications/<repo>/train.json`,
com resumo em `auto-publish.json`. Não inicie observadores duplicados.
O publish integral legado escreve ambos os splits e só deve ser usado quando
uma execução controla os dois. Consulte o [manual do rotulador](../tools/dataset_task_labeler/README.md).

Próxima etapa do trabalho existente: [geração SFT local](geracao-cutia.md).
