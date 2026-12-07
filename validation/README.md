# Validação em GPU

Bateria que confirma em hardware real o que a suíte de testes só consegue
verificar em CPU: detecção de GPU, dimensionamento do motor em tempo de
execução, vazão, réplicas, interrupção, juízes e o caminho do Slurm.

Rode depois de qualquer mudança em `hardware.py`, `runtime_engine.py`, nos
scripts de lançamento ou na versão do vLLM.

## Preparação (nó de login)

```bash
# 1. Corpus real: artigos médios e teses longas da extração do nemo-extractor.
python3 validation/build_corpus.py \
  --source "$EXTRACAO/scielo_consolidated_20260502:12000:40000:24" \
  --source "$EXTRACAO/consolidated_20260503:120000:350000:4" \
  --output runs/validation-corpus.jsonl

# 2. Planos. Sem parâmetros de motor: o dimensionamento é o que se testa.
for N in t5-smoke t8-replicas t9-resume t13-slurm; do
  sftd plan --config validation/configs/$N.json --run-dir runs/validation/$N
done
sftd plan --config validation/configs/t6-throughput.json --run-dir runs/validation/t6a-batch1
sftd plan --config validation/configs/t6-throughput.json --run-dir runs/validation/t6b-derived
```

## Execução

```bash
validation/submit_battery.sh                # assim que houver recurso
validation/submit_battery.sh --after 10934  # depois de outro job terminar
```

A cadeia nunca usa mais GPUs que `SFT_MAX_GPUS`:

| Job | Recurso | Testes |
|---|---|---|
| V0 | CPU | T1 suíte, T2 imagem CUDA, download dos pesos |
| V1 | 4 GPUs | T3 detecção, T5 smoke, T6 vazão, T7 feedback, T8 réplicas, T9 retomada, T15 balanço de respostas, T16 cobertura |
| V2 | 2 GPUs | T10 juiz mR3, T11 amostra para leitura, T12 concordância (e T12:joint, formato conjunto), T14 sensibilidade dos juízes |
| T13 | 4 × 1 GPU | `slurm/submit_generate.sh` + finalize |
| V4 | CPU | T13 e o relatório |

Se a imagem CUDA não construir, o V0 falha e os jobs de GPU são cancelados pela
dependência, em vez de gastar alocação repetindo o mesmo build.

## Resultado

`runs/validation/results/REPORT.md`, gerado a partir de `results.jsonl`. Logs em
`runs/validation/results/` e `logs/validation/`.

O T11 é manual: `t11_review_sample.md` traz 30 exemplos com as notas dos dois
juízes ao lado do texto, sorteados entre documentos e tarefas
(`validation/t11_sample.py`; o `.jsonl` ao lado tem os mesmos dados). Concordância entre juízes mede consistência, não acerto
— só a leitura humana diz se as notas do mR3 fazem sentido para a nossa rubrica.

O T14 (`probe.py`) é a parte automática dessa pergunta. Ele degrada 60 exemplos
aceitos de quatro jeitos, cada um mirando um critério, e mede quantas vezes cada
juiz baixa a nota daquele critério. Passa com detecção média de 70%
(`SFT_V2_PROBE_MIN_DETECTION`) nas três sondas que um juiz deve perceber: resposta
de outro documento, resposta de outra tarefa e instrução apoiada em tabela
oculta. A sonda de acentos aparece no relatório como informativa. Nenhum juiz
testado a percebe, e ortografia fica com o contrato (`probe.py`, `VERDICT_PROBES`).
As notas por exemplo ficam em `t14_scores.jsonl`.
O `T12:joint` e o `T14:joint` repetem o segundo juiz no formato `rubric`, só para
comparação, e entram como informativos.

O T16 é informativo: mede quantos exemplos aceitos citam um trecho que outro
exemplo do mesmo documento já citou, contra a linha de base das rodadas 5 a 7
(47%).

O T15 olha a distribuição das respostas aceitas no T8. Ele falha se uma tarefa
rotulada concentrar mais de 70% dos exemplos num rótulo só, como aconteceu antes
do balanceamento (100% "Implicação").

O T9 pode sair **inconclusivo**: se a run terminou antes da interrupção, nada foi
testado. Aumente `T9_INTERRUPT_AFTER` ou use um plano maior.
