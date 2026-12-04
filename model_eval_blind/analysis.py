"""Independent statistics and Markdown reports for the blind Sol evaluation.

This module never reads credentials or contacts an API. Model identities are
joined only after validating complete, paired blind evaluations.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
import math
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np


CRITERIA = ("fidelidade", "cumprimento", "autocontencao", "correcao", "portugues")
CRITERION_LABELS = {
    "fidelidade": "Fidelidade",
    "cumprimento": "Tarefa",
    "autocontencao": "Autocontenção",
    "correcao": "Correção",
    "portugues": "Português",
}
JUDGE_MODEL = "gpt-6.2-sol"
REPETITIONS = frozenset({1, 2, 3})
CALIBRATION_THRESHOLDS = {"spearman": 0.70, "median_qwk": 0.60, "mae": 0.75}


def _scores(result: dict[str, Any]) -> np.ndarray:
    if not isinstance(result, dict):
        raise ValueError("O resultado deve ser um objeto com cinco critérios.")
    values = []
    for name in CRITERIA:
        criterion = result.get(name, {})
        value = criterion.get("nota") if isinstance(criterion, dict) else None
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 5:
            raise ValueError(f"Nota inválida para o critério {name}.")
        values.append(value)
    return np.array(values, dtype=float)


def _completed_results(
    events: list[dict], candidate_ids: set[str], *, phase: str
) -> dict[str, dict[int, np.ndarray]]:
    completed: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    for event in events:
        if event.get("phase") != phase or event.get("status") != "completed":
            continue
        blind_id = event.get("blind_id")
        if blind_id not in candidate_ids:
            # Calibration events of the other split are not part of this metric.
            if phase in {"pilot", "development"}:
                continue
            raise ValueError("Há resultado completo de uma saída desconhecida.")
        if event.get("judge_model", JUDGE_MODEL) != JUDGE_MODEL:
            raise ValueError("Resultados de outro juiz não podem ser agregados.")
        repetition = event.get("repetition")
        if isinstance(repetition, bool) or repetition not in REPETITIONS:
            raise ValueError("Cada avaliação deve usar as repetições 1, 2 e 3.")
        if repetition in completed[blind_id]:
            raise ValueError("Há resultado completo duplicado para uma repetição.")
        completed[blind_id][repetition] = _scores(event.get("result", {}))
    return dict(completed)


def _median_scores(results: dict[int, np.ndarray]) -> np.ndarray:
    if set(results) != REPETITIONS:
        raise ValueError("São necessárias três avaliações válidas por saída.")
    return np.median(np.stack([results[index] for index in sorted(REPETITIONS)]), axis=0)


def _failed_checks(candidate: dict) -> int:
    return sum(
        isinstance(check, dict) and check.get("status") == "reprovado"
        for check in candidate.get("checks", [])
    )


def _aggregate(rows: list[dict]) -> dict:
    array = np.array([[row["scores"][name] for name in CRITERIA] for row in rows])
    acceptable_count = sum(row["acceptable"] for row in rows)
    return {
        "n_items": len(rows),
        "scores": {name: float(array[:, index].mean()) for index, name in enumerate(CRITERIA)},
        "mean": float(np.mean([row["mean"] for row in rows])),
        "acceptable_count": acceptable_count,
        "acceptable_rate": acceptable_count / len(rows),
        "objective_failure_count": sum(row["objective_failure_count"] > 0 for row in rows),
        "objective_check_failure_count": sum(row["objective_failure_count"] for row in rows),
        "mean_repeat_score_std": float(np.mean([row.get("repeat_score_std", 0.0) for row in rows])),
    }


def summarize_results(
    candidates: list[dict],
    key_rows: list[dict],
    events: list[dict],
    *,
    bootstrap_samples: int = 10_000,
    seed: int = 20261204,
) -> dict:
    """Summarize complete full evaluations with paired document bootstrap.

    Smaller datasets are accepted for tests, but every item must contain the
    same set of generators and every output must have exactly three results.
    No missing score is imputed, and pilot results are never production scores.
    """
    if not candidates:
        raise ValueError("Não há saídas para agregar.")
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int) or bootstrap_samples < 1:
        raise ValueError("O número de amostras bootstrap deve ser positivo.")
    candidate_ids = [candidate.get("blind_id") for candidate in candidates]
    if any(not isinstance(value, str) or not value for value in candidate_ids):
        raise ValueError("Cada saída deve ter um identificador cego.")
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Há identificadores cegos duplicados.")
    keys = {}
    for row in key_rows:
        blind_id = row.get("id_saida_cega")
        if blind_id in keys:
            raise ValueError("A chave contém um identificador cego duplicado.")
        keys[blind_id] = row
    if set(keys) != set(candidate_ids):
        raise ValueError("A chave e as saídas não têm cobertura idêntica.")
    results = _completed_results(events, set(candidate_ids), phase="full")
    rows = []
    item_models: dict[str, set[str]] = defaultdict(set)
    item_context = {}
    model_ids = set()
    for candidate in candidates:
        blind_id = candidate["blind_id"]
        key = keys[blind_id]
        if key.get("id_item") != candidate.get("id_item"):
            raise ValueError("O item da chave difere do item da saída.")
        model_id = key.get("model_id")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("A chave não identifica o gerador de uma saída.")
        item_id = candidate.get("id_item")
        cluster = candidate.get("document_cluster")
        task, difficulty = candidate.get("tarefa"), candidate.get("dificuldade")
        if any(not isinstance(value, str) or not value for value in (item_id, cluster, task, difficulty)):
            raise ValueError("Item, documento, tarefa e dificuldade devem estar presentes.")
        context = (cluster, task, difficulty)
        if item_id in item_context and item_context[item_id] != context:
            raise ValueError("Os geradores de um item não compartilham o mesmo contexto.")
        item_context[item_id] = context
        if model_id in item_models[item_id]:
            raise ValueError("Há duas saídas do mesmo gerador no mesmo item.")
        item_models[item_id].add(model_id)
        model_ids.add(model_id)
        values = _median_scores(results.get(blind_id, {}))
        repeat_values = np.stack([results[blind_id][index] for index in sorted(REPETITIONS)])
        failures = _failed_checks(candidate)
        mean_score = float(values.mean())
        acceptable = bool(
            np.all(values >= 3)
            and values[0] >= 4
            and values[3] >= 4
            and mean_score >= 3.6 - 1e-12
            and not failures
        )
        rows.append({
            "blind_id": blind_id,
            "id_item": item_id,
            "model_id": model_id,
            "document_cluster": cluster,
            "tarefa": task,
            "dificuldade": difficulty,
            "scores": {name: float(values[index]) for index, name in enumerate(CRITERIA)},
            "mean": mean_score,
            "acceptable": acceptable,
            "objective_failure_count": failures,
            "repeat_score_std": float(repeat_values.mean(axis=1).std()),
            "criterion_repeat_std": {name: float(repeat_values[:, index].std()) for index, name in enumerate(CRITERIA)},
        })
    if any(models != model_ids for models in item_models.values()):
        raise ValueError("A cobertura por gerador não é pareada em todos os itens.")

    ordered_models = sorted(model_ids)
    clusters = sorted({context[0] for context in item_context.values()})
    cluster_index = {cluster: index for index, cluster in enumerate(clusters)}
    model_index = {model: index for index, model in enumerate(ordered_models)}
    cluster_sums = np.zeros((len(clusters), len(ordered_models)))
    cluster_counts = np.zeros(len(clusters), dtype=int)
    for context in item_context.values():
        cluster_counts[cluster_index[context[0]]] += 1
    for row in rows:
        cluster_sums[cluster_index[row["document_cluster"]], model_index[row["model_id"]]] += row["mean"]
    rng = np.random.default_rng(seed)
    # A shared resample preserves all generator pairs. Repeated documents keep
    # all of their items, rather than being mistaken for independent examples.
    bootstrap = np.empty((bootstrap_samples, len(ordered_models)))
    for start in range(0, bootstrap_samples, 1000):
        end = min(start + 1000, bootstrap_samples)
        draw = rng.integers(0, len(clusters), size=(end - start, len(clusters)))
        bootstrap[start:end] = cluster_sums[draw].sum(axis=1) / cluster_counts[draw].sum(axis=1)[:, None]

    models = []
    by_task, by_difficulty = [], []
    for model_id in ordered_models:
        selected = [row for row in rows if row["model_id"] == model_id]
        record = {"model_id": model_id, **_aggregate(selected)}
        record["ci95"] = np.quantile(bootstrap[:, model_index[model_id]], [0.025, 0.975]).tolist()
        models.append(record)
        for field, destination in (("tarefa", by_task), ("dificuldade", by_difficulty)):
            for value in sorted({row[field] for row in selected}):
                destination.append({"model_id": model_id, field: value, **_aggregate([row for row in selected if row[field] == value])})
    models.sort(key=lambda record: (-record["mean"], record["model_id"]))
    model_means = {record["model_id"]: record["mean"] for record in models}
    pairwise = []
    for first, second in combinations(ordered_models, 2):
        differences = bootstrap[:, model_index[first]] - bootstrap[:, model_index[second]]
        interval = np.quantile(differences, [0.025, 0.975]).tolist()
        pairwise.append({
            "model_a": first,
            "model_b": second,
            "mean_difference": model_means[first] - model_means[second],
            "ci95": interval,
            "includes_zero": bool(interval[0] <= 0 <= interval[1]),
        })
    return {
        "status": "complete",
        "judge_model": JUDGE_MODEL,
        "candidate_count": len(rows),
        "item_count": len(item_context),
        "document_count": len(clusters),
        "task_count": len({row["tarefa"] for row in rows}),
        "model_count": len(models),
        "valid_results": len(rows) * len(REPETITIONS),
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_unit": "document_cluster",
        "seed": seed,
        "models": models,
        "by_task": by_task,
        "by_difficulty": by_difficulty,
        "pairwise_differences": pairwise,
        "responses": rows,
    }


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranked = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranked[order[start:end]] = (start + 1 + end) / 2
        start = end
    return ranked


def _spearman(first: np.ndarray, second: np.ndarray) -> float | None:
    if len(first) < 2:
        return None
    a, b = _ranks(first), _ranks(second)
    a, b = a - a.mean(), b - b.mean()
    denominator = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    return float(np.clip(np.dot(a, b) / denominator, -1, 1)) if denominator else None


def _quadratic_kappa(first: np.ndarray, second: np.ndarray) -> float | None:
    observed = np.zeros((5, 5))
    np.add.at(observed, (first.astype(int) - 1, second.astype(int) - 1), 1)
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / len(first)
    weights = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2 / 16
    denominator = float((weights * expected).sum())
    if denominator == 0:
        return None
    return float(1 - (weights * observed).sum() / denominator)


def calibration_metrics(reference: list[dict], events: list[dict], *, split: str = "validation", phase: str = "pilot") -> dict:
    """Compare median Sol scores with a frozen, AI-annotated split.

    Only the validation split approves the judge. The development split uses
    the same metrics as an informative check while the rubric is adjusted.
    """
    if split not in {"validation", "development"}:
        raise ValueError("Divisão de calibração desconhecida.")
    validation = [row for row in reference if row.get("split") == split]
    ids = [row.get("blind_id") for row in validation]
    if any(not isinstance(value, str) or not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("A referência de validação contém IDs vazios ou duplicados.")
    output = {
        "status": "blocked",
        "passed": False,
        "judge_model": JUDGE_MODEL,
        "reference_type": "Referência de IA; sem validação humana independente",
        "split": split,
        "validation_count": len(validation),
        "thresholds": dict(CALIBRATION_THRESHOLDS),
        "spearman": None,
        "criterion_qwk": {name: None for name in CRITERIA},
        "median_qwk": None,
        "mae": None,
        "issues": [],
    }
    if not validation:
        output["issues"].append("Referência de validação não disponível.")
        return output
    results = _completed_results(events, set(ids), phase=phase)
    missing = [blind_id for blind_id in ids if set(results.get(blind_id, {})) != REPETITIONS]
    if missing:
        output["missing_blind_ids"] = missing
        output["issues"].append("Faltam três avaliações válidas para parte da validação.")
        return output
    expected = np.stack([_scores(row.get("result", {})) for row in validation])
    actual = np.stack([_median_scores(results[row["blind_id"]]) for row in validation])
    output["spearman"] = _spearman(expected.mean(axis=1), actual.mean(axis=1))
    output["mae"] = float(np.abs(expected - actual).mean())
    output["criterion_qwk"] = {
        name: _quadratic_kappa(expected[:, index], actual[:, index])
        for index, name in enumerate(CRITERIA)
    }
    kappas = list(output["criterion_qwk"].values())
    if all(value is not None for value in kappas):
        output["median_qwk"] = float(median(kappas))
    if output["spearman"] is None or output["median_qwk"] is None:
        output["issues"].append("Concordância indefinida por falta de variância; não equivale a aprovação.")
    output["passed"] = bool(
        output["spearman"] is not None
        and output["median_qwk"] is not None
        and output["spearman"] >= CALIBRATION_THRESHOLDS["spearman"]
        and output["median_qwk"] >= CALIBRATION_THRESHOLDS["median_qwk"]
        and output["mae"] <= CALIBRATION_THRESHOLDS["mae"]
    )
    output["status"] = "passed" if output["passed"] else "failed"
    if not output["passed"] and not output["issues"]:
        output["issues"].append("A concordância não atingiu os limites definidos para o projeto.")
    return output


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number:.{digits}f}".replace(".", ",") if math.isfinite(number) else "—"


def _money(value: Any) -> str:
    return f"US${_number(value, 6)}"


def _interval(value: list[float] | None) -> str:
    return f"[{_number(value[0])}; {_number(value[1])}]" if value else "—"


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(map(_cell, headers)) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(_cell, row)) + " |" for row in rows)
    return "\n".join(lines)


ANNOTATOR_LABELS = {
    "codex": "Codex",
    "claude-opus-5-5": "Claude Opus 5.5, que assumiu a anotação prevista para o Codex",
}


def _annotator(context: dict) -> str:
    name = context.get("annotator")
    return ANNOTATOR_LABELS.get(name, name) if name else "não registrado"


def _provenance_section(context: dict) -> list[str]:
    kind = context.get("provenance_kind")
    if kind == "original":
        return [
            "## Proveniência dos contratos",
            "Variantes, instruções, formatos e payloads vieram dos registros originais da geração, associados por braço e candidate_id.",
        ]
    replay = context.get("replay")
    if kind != "replay" or not replay:
        return ["## Proveniência dos contratos", "Contratos ainda não preparados."]
    spec = replay.get("spec") or {}
    return [
        "## Proveniência dos contratos",
        "Os `run.db` dos sete braços, gerados na DGX H100, não estavam disponíveis. Os contratos foram reconstruídos pelo replay determinístico do plano, com código e dados fixados:",
        _table(["Elemento", "Valor fixado"], [
            ["Pool de documentos", f"`{spec.get('pool_repo')}` @ `{spec.get('pool_revision')}`, `{spec.get('pool_file')}`"],
            ["SHA-256 do shard", (replay.get("pool_shard") or {}).get("sha256", "não registrado")],
            ["Seleção dos 200 documentos", f"`random.Random({spec.get('selection_seed')}).shuffle` sobre as {spec.get('expected_shard_rows')} linhas; primeiros {spec.get('selection_size')}"],
            ["Planner e variantes", f"`assigned-v1`, `VariantScheduler(seed={spec.get('plan_seed')})`"],
            ["Código do gerador", f"`{spec.get('code_package')}` @ `{spec.get('code_revision')}`, estilo `{spec.get('style')}`"],
            ["Hash do plano completo", replay.get("plan_hash", "não registrado")],
        ]),
        f"Verificação: o replay produz {replay.get('planned_pairs')} pares, o total publicado no card do dataset. "
        f"Ele reproduz {replay.get('matched_slots')} de 50 slots e {replay.get('provenance_rows')} de 350 saídas com documento, tarefa e dificuldade idênticos aos da amostra cega. "
        "As variantes reconstruídas também coincidem com o rótulo exibido em todas as saídas de resposta exata: classe Sim/Não, veredito, nota de similaridade, relação de implicação e estado de verificação.",
        "A revisão do código foi inferida. O estilo `direct` é o único compatível com as saídas sem `<think>`, e a configuração `direct` antecede a troca para `think` às 14:46 de 01/12. "
        "Nas duas revisões candidatas, `7f19f1b` e `45a63dc`, 48 dos 50 contratos são idênticos. Os dois itens de `reasoning` diferem apenas na demonstração sintética, e as 14 saídas seguem o formato curto da demonstração de `7f19f1b`.",
        "Limitações: os payloads brutos dos geradores não são recuperáveis. A alternativa marcada como correta e os operandos dos cálculos ficam como verificações não verificáveis, e a correção dessas respostas é julgada só pelo Sol. "
        "Também não há exemplo renderizado arquivado de forma independente: o conteúdo avaliado é o publicado no dataset cego.",
    ]


def _costs(execution: dict) -> tuple[float, float, float]:
    known = float(execution.get("known_cost_usd", execution.get("cost_usd", 0)) or 0)
    liability = float(execution.get("estimated_liability_usd", 0) or 0)
    conservative = float(execution.get("cost_usd", known + liability) or 0)
    return known, liability, conservative


def write_reports(
    report_dir: Path,
    *,
    summary: dict | None,
    calibration: dict | None,
    execution: dict,
    context: dict,
) -> list[Path]:
    """Write the two requested reports, including honest blocked diagnostics."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    generated = context.get("generated_at") or datetime.now(timezone.utc).isoformat()
    blockers = list(context.get("blockers", []))
    complete = bool(
        summary is not None and summary.get("status") == "complete"
        and calibration and calibration.get("passed") and not blockers
    )
    if summary is not None and not (calibration and calibration.get("passed")):
        blockers.append("A calibração do juiz ainda não foi aprovada; resultados não liberados como ranking final.")
    status = "Concluída" if complete else "Bloqueada / sem ranking final"
    known, liability, conservative = _costs(execution)
    report = [
        "# Relatório da avaliação cega",
        f"Gerado em UTC: {_cell(generated)}. Juiz exclusivo: `{JUDGE_MODEL}`.",
        f"**Estado: {status}.**",
        "## Cobertura e reprodutibilidade",
        _table(["Medida", "Valor"], [
            ["Versão da pipeline", context.get("pipeline_version", "não informada")],
            ["Execução", context.get("run_name", "não informada")],
            ["Revisão do dataset", context.get("dataset_revision", "não informada")],
            ["Saídas disponíveis", context.get("candidate_count", "não informado")],
            ["Itens disponíveis", context.get("item_count", "não informado")],
            ["Tarefas disponíveis", context.get("task_count", "não informado")],
            ["Documentos distintos disponíveis", context.get("document_count", "não informado")],
            ["Geradores disponíveis", context.get("model_count", "não informado")],
            ["Chamadas OpenAI registradas", execution.get("total_calls", 0)],
            ["Saídas com ao menos uma avaliação válida na produção", summary["candidate_count"] if complete else execution.get("evaluated_candidates", 0)],
            ["Avaliações válidas na produção", summary["valid_results"] if complete else execution.get("valid_results", 0)],
        ]),
        "## Implementação e metodologia",
        "A pipeline separa dados cegos e chave de identidades; o juiz recebe uma saída por chamada. "
        "A associação de cada saída ao seu contrato usa braço e candidate_id, pois candidate_id se repete entre braços. A chave identifica autoria, sem fornecer um gabarito factual independente.",
        "O juiz recebe somente documento, tarefa, variante, dificuldade, instruções e formato de resposta do contrato, letra A–G e o exemplo. Identificadores de modelo, braço, candidato e documento ficam fora da requisição.",
        "São previstas três repetições independentes, ordem embaralhada e justificativa antes da nota. "
        "Os cinco critérios recebem notas de 1 a 5 e pesos iguais: fidelidade, cumprimento da tarefa/variante, autocontenção, correção e português.",
        "A mediana de cada critério nas três repetições forma a nota da saída; a média dos cinco critérios forma sua nota global. "
        "A nota do gerador é a média dos seus itens. Autocontenção usa o contexto visível instrucao + entrada; o documento externo serve à verificação factual.",
        "A aceitabilidade requer todos os critérios ≥3, fidelidade e correção ≥4, média ≥3,6 e nenhuma reprovação objetiva. "
        "Verificações sem evidência suficiente são não verificáveis, sem aprovação ou reprovação inventada.",
        *_provenance_section(context),
    ]
    if context.get("disclosures"):
        report.append("## Desvios do plano e divulgações")
        report.extend(f"- {_cell(note)}" for note in context["disclosures"])
    report.extend([
        "## Calibração do juiz",
        f"A calibração usa uma referência de IA, produzida por {_cell(_annotator(context))}, sem consultar a chave nem as notas do juiz"
        + (" (exceções em «Desvios do plano e divulgações»)" if context.get("disclosures") else "") + ". "
        "Não representa validação humana independente. "
        "O desenvolvimento e a validação são separados por documento. O desenvolvimento serve só para conferir a rubrica, e somente a validação aprova o juiz.",
    ])
    history = context.get("rubric_history") or []
    if history:
        report.append(_table(["Versão da rubrica", "Mudança"], [[version, change] for version, change in history]))
    for record in context.get("development", []):
        report.append(_table(["Desenvolvimento da rubrica (informativo)", "Resultado"], [
            ["Versão da rubrica", record.get("rubric_version") or "não informada"],
            ["Hash da rubrica", record.get("rubric_hash", "não informado")],
            ["Saídas", record.get("validation_count", 0)],
            ["Spearman global", _number(record.get("spearman"), 4)],
            ["Mediana do kappa quadrático", _number(record.get("median_qwk"), 4)],
            ["Erro absoluto médio", _number(record.get("mae"), 4)],
        ]))
    configuration = context.get("judge_configuration", {})
    if configuration:
        report.extend([
            _table(["Configuração congelada do juiz", "Valor"], [
                ["Versão da rubrica", configuration.get("rubric_version", "não informada")],
                ["Versão do schema", configuration.get("schema_version", "não informada")],
                ["Hash da rubrica", configuration.get("rubric_hash", "não informado")],
                ["Hash do schema", configuration.get("schema_hash", "não informado")],
                ["Esforço de raciocínio", configuration.get("reasoning_effort", "não informado")],
                ["Limite de tokens de saída", configuration.get("max_output_tokens", "não informado")],
            ]),
        ])
    if calibration:
        report.append(_table(["Medida", "Resultado"], [
            ["Estado", calibration.get("status", "não informado")],
            ["Saídas na validação", calibration.get("validation_count", 0)],
            ["Spearman global (mínimo 0,70)", _number(calibration.get("spearman"), 4)],
            ["Mediana do kappa quadrático (mínimo 0,60)", _number(calibration.get("median_qwk"), 4)],
            ["Erro absoluto médio (máximo 0,75)", _number(calibration.get("mae"), 4)],
            ["Juiz aprovado", "sim" if calibration.get("passed") else "não"],
        ]))
        per_criterion = calibration.get("criterion_qwk")
        if isinstance(per_criterion, dict) and per_criterion:
            report.append(_table(["Critério", "Kappa quadrático na validação"], [
                [criterion, _number(value, 4)] for criterion, value in per_criterion.items()
            ]))
            report.append(
                "O limite de aprovação vale para a mediana dos cinco critérios. Critérios abaixo de 0,60 "
                "isoladamente têm concordância mais fraca com a referência e pedem leitura cautelosa."
            )
        for issue in calibration.get("issues", []):
            report.append(f"- {_cell(issue)}")
    else:
        report.append("Calibração não executada ou resultados de validação ainda indisponíveis.")
    report.extend([
        "## Custos e consumo",
        _table(["Apuração", "Valor"], [
            ["Custo conhecido calculado pelo uso registrado", _money(known)],
            ["Responsabilidade estimada de chamadas sem uso confirmado", _money(liability)],
            ["Custo conservador conhecido + estimado", _money(conservative)],
        ]),
    ])
    usage = execution.get("usage", {})
    if usage:
        report.append(_table(["Tokens", "Quantidade"], [
            ["Entrada", usage.get("input_tokens", "não informado")],
            ["Saída total, incluindo raciocínio", usage.get("output_tokens", "não informado")],
            ["Raciocínio, parcela da saída total", usage.get("reasoning_tokens", "não informado")],
        ]))
    phases = execution.get("phases", {})
    if isinstance(phases, dict) and phases:
        report.append(_table(["Etapa", "Chamadas", "Custo conhecido", "Responsabilidade estimada", "Custo conservador"], [
            [phase, record.get("attempted_calls", 0), *map(_money, _costs(record))]
            for phase, record in phases.items() if isinstance(record, dict)
        ]))
    calls = int(execution.get("total_calls", 0) or 0)
    if calls:
        per_call = known / calls
        observed = f"Custo médio observado: {_money(per_call)} por chamada, em {calls} chamadas registradas."
        if not complete:
            observed += f" Nesse ritmo, as 1.050 chamadas de produção custariam cerca de {_money(per_call * 1050)}."
        report.append(observed)
    report.extend([
        "### Estimativa anterior à execução",
        "Tarifa Standard de referência em 04/12/2026: US$2 por milhão de tokens de entrada e US$10 por milhão de tokens de saída. "
        "[Preços oficiais](https://developers.openai.com/api/docs/pricing). "
        "A previsão reserva 4.000 tokens de entrada e 1.600 (base) ou 3.600 (ampliado) tokens totais de saída por chamada.",
        _table(["Etapa", "Chamadas previstas", "Base", "Ampliado"], [
            ["Calibração", 150, "US$3,60", "US$6,60"],
            ["Avaliação completa", 1050, "US$25,20", "US$46,20"],
            ["Total", 1200, "US$28,80", "US$52,80"],
        ]),
        "A previsão não inclui impostos, novas tentativas ou novos ciclos de calibração. O cenário ampliado não é um teto. "
        "Tokens de raciocínio já integram output_tokens e não são somados novamente ao custo conhecido. "
        "Responsabilidade estimada é uma reserva conservadora, não confirmação de cobrança pela OpenAI.",
        "## Resultados e limites",
        "A amostra upstream foi selecionada entre 2.905 pares aceitos por todos os sete geradores, com aceite de formato. "
        "Ela permite comparar a qualidade nesta interseção, sem medir a taxa global de rejeição ou de inaplicabilidade. "
        "[Descrição do dataset](https://huggingface.co/datasets/br-llm-data/cutia-sft-generator-blind-eval-v1).",
    ])
    if complete:
        best = summary["models"][0]
        report.append(
            f"A avaliação contém {summary['candidate_count']} saídas e {summary['valid_results']} julgamentos válidos. "
            f"A maior média descritiva foi de `{_cell(best['model_id'])}`: {_number(best['mean'])}/5 "
            f"(IC95% {_interval(best['ci95'])}). A ordenação não demonstra, sozinha, superioridade estatística."
        )
        report.append(
            f"Os intervalos usam {summary['bootstrap_samples']} reamostragens pareadas por documento "
            f"({summary['document_count']} clusters; semente {summary['seed']}). "
            "Os intervalos das diferenças são exploratórios, sem correção por múltiplas comparações. "
            "Uma diferença cujo IC inclui zero é inconclusiva; isso não prova equivalência entre modelos. "
            "Resultados por tarefa, com apenas dois itens no dataset atual, são descritivos."
        )
        report.extend([
            "### Consistência entre as três repetições",
            _table(["Modelo gerador", "Desvio-padrão médio da nota entre repetições"], [
                [row["model_id"], _number(row.get("mean_repeat_score_std"), 4)] for row in summary["models"]
            ]),
        ])
    else:
        report.append("A avaliação de produção ainda não foi concluída e validada. As notas finais e o ranking de geradores permanecem indisponíveis.")
    if blockers:
        report.append("### Pendências que impedem concluir")
        report.extend(f"- {_cell(blocker)}" for blocker in blockers)
    tests = context.get("tests_summary")
    if tests:
        report.extend(["## Verificação da implementação", _cell(tests)])

    condensed = [
        "# Resultados condensados por modelo gerador",
        f"Juiz exclusivo: `{JUDGE_MODEL}`. **Estado: {status}.**",
        "Notas de 1 a 5; pesos iguais. Ordenação pela média global. Os nomes são associados às saídas somente após congelar as avaliações.",
    ]
    headers = ["Modelo gerador", "Itens", "Fidelidade", "Tarefa", "Autocontenção", "Correção", "Português", "Média", "IC95%", "Aceitáveis", "Falhas objetivas"]
    if complete:
        condensed.append(_table(headers, [[
            row["model_id"], row["n_items"],
            *[_number(row["scores"][name]) for name in CRITERIA],
            _number(row["mean"]), _interval(row["ci95"]),
            f"{row['acceptable_count']}/{row['n_items']} ({_number(100 * row['acceptable_rate'])}%)",
            row["objective_failure_count"],
        ] for row in summary["models"]]))
        condensed.extend([
            "Falhas objetivas conta saídas com ao menos uma verificação reprovada. "
            "Verificações não verificáveis não são tratadas como aprovações. "
            "Os ICs preservam o pareamento e o agrupamento por documento.",
            "## Diferenças pareadas de médias",
            _table(["Modelo A", "Modelo B", "Diferença A − B", "IC95%", "Interpretação"], [[
                row["model_a"], row["model_b"], _number(row["mean_difference"]), _interval(row["ci95"]),
                "inconclusiva" if row["includes_zero"] else "IC exploratório exclui zero",
            ] for row in summary["pairwise_differences"]]),
        ])
        for field, title, records in (("tarefa", "Por tarefa", summary["by_task"]), ("dificuldade", "Por dificuldade", summary["by_difficulty"])):
            condensed.extend([
                f"## {title}",
                _table(["Modelo gerador", title.removeprefix("Por ").capitalize(), "Itens", "Média", "Aceitáveis", "Falhas objetivas"], [[
                    row["model_id"], row[field], row["n_items"], _number(row["mean"]),
                    f"{row['acceptable_count']}/{row['n_items']}", row["objective_failure_count"],
                ] for row in records]),
            ])
        condensed.append("As tabelas por tarefa e dificuldade são descritivas. Há somente dois itens por tarefa no dataset atual. "
                         f"A calibração usa uma referência produzida por IA ({_cell(_annotator(context))}), sem validação humana independente.")
    else:
        names = context.get("model_names") or ["Identidades preservadas; avaliação pendente"]
        condensed.append(_table(headers, [[name, 0, *(["—"] * 7), "—", "—"] for name in names]))
        condensed.append("Traços indicam resultado indisponível, não nota zero. Nenhum modelo foi ordenado por qualidade.")
        if blockers:
            condensed.append("## Pendências")
            condensed.extend(f"- {_cell(blocker)}" for blocker in blockers)
    paths = [report_dir / "relatorio_avaliacao.md", report_dir / "resultados_modelos.md"]
    for path, sections in zip(paths, (report, condensed), strict=True):
        path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return paths
