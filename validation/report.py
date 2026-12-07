"""Render the validation results into a Markdown report. Standard library only.

    python3 validation/report.py runs/validation/results

Reads results.jsonl (one line per recorded test, possibly several per test from
reruns: the last one wins) and writes REPORT.md next to it.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from probe import INFORMATIVE_PROBES, VERDICT_PROBES, verdict_rate


ORDER = [
    ("T1", "Suíte em CPU dentro da imagem"),
    ("T2", "Imagem CUDA constrói e importa AsyncLLM"),
    ("T3:all", "Detecção: 4 GPUs"),
    ("T3:filtered", "Detecção: CUDA_VISIBLE_DEVICES=1,3"),
    ("T3:one", "Detecção: 1 GPU"),
    ("T5", "Smoke: 1 artigo x 25 tarefas"),
    ("T6a", "Vazão: lote 1"),
    ("T6b", "Vazão: lote derivado"),
    ("T6", "Vazão: lote derivado contra lote 1"),
    ("T7", "Retentativa carrega o diagnóstico"),
    ("T8:integrity", "Réplicas automáticas: integridade"),
    ("T8:summary", "Réplicas automáticas: produção"),
    ("T9", "Interrupção e retomada"),
    ("T10", "Juiz mR3 por HTTP, concorrente"),
    ("T11", "Amostra para revisão humana"),
    ("T12", "Concordância mR3 x segundo juiz (um critério por chamada)"),
    ("T12:joint", "Mesmo juiz com todos os critérios numa chamada"),
    ("T13", "Caminho Slurm: stage-in único e finalize"),
    ("T14:mr3", "Sensibilidade: mR3 nota a degradação?"),
    ("T14:second", "Sensibilidade: segundo juiz, um critério por chamada"),
    ("T14:joint", "Sensibilidade: segundo juiz, critérios juntos"),
    ("T15", "Balanço de respostas nas tarefas rotuladas"),
    ("T16", "Cobertura: exemplos que repetem trechos do mesmo documento"),
]

ICON = {
    "pass": "passou",
    "fail": "FALHOU",
    "skip": "pulado",
    "inconclusive": "inconclusivo",
    "manual": "manual",
    "info": "informativo",
}


def _load(path: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    if not path.exists():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            latest[row["test"]] = row
    return latest


def _highlight(test: str, detail: dict) -> str:
    try:
        if test == "T1":
            return detail.get("summary", "")
        if test == "T2":
            return detail.get("import_check") or detail.get("tail", "")[:120]
        if test.startswith("T3"):
            return (f"{detail.get('gpu_count')} de {detail.get('expected')} GPU(s), "
                    f"{detail.get('interconnect')}, réplicas={detail.get('replicas')}")
        if test in ("T5", "T6a", "T6b", "T8:summary"):
            engine = next(iter((detail.get("engines") or {}).values()), None) or {}
            slots = detail.get("slots") or {}
            return (f"aceitos {slots.get('accepted', 0)}, esgotados {detail.get('exhausted', 0)}, "
                    f"max_num_seqs={engine.get('max_num_seqs')}, tp={engine.get('tensor_parallel_size')}")
        if test == "T6":
            a, b = detail.get("batch1") or {}, detail.get("derived") or {}
            return (f"**{detail.get('speedup')}x** — {a.get('requests_per_minute')} → "
                    f"{b.get('requests_per_minute')} req/min; GPU {a.get('gpu_utilization')}% → "
                    f"{b.get('gpu_utilization')}%")
        if test == "T7":
            return (f"{detail.get('carrying_diagnosis', 0)} de {detail.get('expected_diagnosis', 0)} "
                    f"retentativas diagnosticáveis com diagnóstico no fim do payload")
        if test == "T8:integrity" or test == "T13":
            formats = detail.get("checkpoint_formats") or detail.get("integrity", {}).get("checkpoint_formats") or {}
            dup = any(item["rows"] != item["unique"] for item in formats.values())
            split = detail.get("documents_split_across_shards", detail.get("integrity", {}).get("documents_split_across_shards"))
            return f"duplicatas: {'SIM' if dup else 'não'}; documentos divididos entre shards: {split}"
        if test == "T9":
            return (f"{detail.get('terminal_before_resume')}/{detail.get('slots')} terminais antes de retomar; "
                    f"interrompido no meio: {detail.get('interrupted_mid_run')}")
        if test == "T10":
            return (f"{detail.get('scored')} pontuados em {detail.get('seconds')}s; "
                    f"pico de {detail.get('peak_running_requests')} requisições simultâneas; "
                    f"{detail.get('malformed')} malformadas")
        if test in ("T12", "T12:joint"):
            if "compared" not in detail:
                return ", ".join(f"{key}={value}" for key, value in detail.items())
            overall = detail.get("overall") or {}
            flat = [item.split(" barely varies")[0].split("/")[-1]
                    for item in detail.get("warnings", []) if "barely varies" in item]
            text = (f"{detail.get('compared')} exemplos; correlação **{overall.get('correlation')}**, "
                    f"a 1 ponto: {overall.get('within_one')}")
            return text + (f"; juiz plano: {', '.join(flat)}" if flat else "")
        if test.startswith("T14"):
            probes = detail.get("probes") or {}
            counted = [f"{kind} {probes[kind].get('detection_rate')}" for kind in VERDICT_PROBES if kind in probes]
            informative = [f"{kind} {probes[kind].get('detection_rate')}" for kind in INFORMATIVE_PROBES if kind in probes]
            text = f"detecção nas 3 sondas **{verdict_rate(probes)}** ({'; '.join(counted)})"
            return text + (f"; informativo: {'; '.join(informative)}" if informative else "")
        if test == "T16":
            base = detail.get("baseline") or {}
            return (f"repetem trecho: **{detail.get('repeated_share')}** (antes {base.get('repeated_share')}); "
                    f"citações na 1ª metade: {detail.get('first_half_share')} (antes {base.get('first_half_share')})")
        if test == "T15":
            collapsed = detail.get("collapsed") or {}
            if collapsed:
                return "colapso em " + ", ".join(sorted(collapsed))
            accepted = detail.get("accepted") or {}
            return "; ".join(
                f"{task}: {'/'.join(str(count) for count in counts.values())}"
                for task, counts in list(accepted.items())[:4]
            )
        if test == "T11":
            return detail.get("sample", "")
    except (AttributeError, TypeError, StopIteration):
        pass
    return ""


def render(results_dir: Path) -> str:
    rows = _load(results_dir / "results.jsonl")
    counts: dict[str, int] = {}
    lines = [
        "# Validação em GPU — Corpus2Instruct",
        "",
        f"Gerado em {time.strftime('%Y-%m-%d %H:%M')} a partir de `results.jsonl`.",
        "",
        "| Teste | O que verifica | Resultado | Destaque |",
        "|---|---|---|---|",
    ]
    for test, description in ORDER:
        row = rows.get(test)
        status = row["status"] if row else "não executado"
        counts[status] = counts.get(status, 0) + 1
        highlight = _highlight(test, row["detail"]) if row else ""
        lines.append(f"| {test} | {description} | {ICON.get(status, status)} | {highlight} |")

    weights = sorted(key for key in rows if key.startswith("weights:"))
    if weights:
        lines += ["", "## Pesos baixados", ""]
        lines += [f"- `{key[8:]}`: {ICON.get(rows[key]['status'], rows[key]['status'])}" for key in weights]

    failed = [test for test, _ in ORDER if rows.get(test, {}).get("status") == "fail"]
    lines += ["", "## Resumo", ""]
    lines.append(", ".join(f"{ICON.get(key, key)}: {value}" for key, value in sorted(counts.items())))
    if failed:
        lines += ["", "Falharam: " + ", ".join(failed) + ". Os logs estão em `results/` e `logs/validation/`."]
    lines += [
        "",
        "## Pendência manual",
        "",
        "O T11 depende de leitura humana: abra `t11_review_sample.jsonl` e confira se as notas do mR3",
        "batem com a sua leitura dos exemplos. Concordância entre juízes (T12) mede consistência, não acerto;",
        "a sensibilidade (T14) mede se o juiz percebe um defeito conhecido.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/validation/results")
    report = render(results_dir)
    (results_dir / "REPORT.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
