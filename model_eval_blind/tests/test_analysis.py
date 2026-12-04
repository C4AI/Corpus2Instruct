from __future__ import annotations

import copy

import pytest

from model_eval_blind.analysis import (
    CRITERIA,
    calibration_metrics,
    summarize_results,
    write_reports,
)


def scored(value: int) -> dict:
    return {
        **{name: {"justificativa": "Evidência observável.", "nota": value} for name in CRITERIA},
        "veredito": "aceitavel" if value >= 4 else "inaceitavel",
    }


def fixture():
    candidates, keys, events = [], [], []
    for item, cluster, first_score in [("i1", "doc-a", 4), ("i2", "doc-b", 3), ("i3", "doc-a", 5)]:
        for label, model, value in [("A", "gen-a", first_score), ("B", "gen-b", first_score - 1)]:
            blind_id = f"{item}-{label}"
            candidates.append({
                "blind_id": blind_id, "id_item": item, "tarefa": "task-1" if item != "i2" else "task-2",
                "dificuldade": "medium", "document_cluster": cluster, "checks": [],
            })
            keys.append({
                "id_saida_cega": blind_id, "id_item": item, "braco": model,
                "model_id": model, "candidate_id": item, "document_id": cluster,
            })
            for repetition in [1, 2, 3]:
                events.append({
                    "blind_id": blind_id, "repetition": repetition, "phase": "full",
                    "status": "completed", "result": scored(value), "judge_model": "gpt-6.2-sol",
                    "cost_usd": 0.01,
                })
    return candidates, keys, events


def test_medians_pilot_exclusion_objective_failures_and_private_join():
    candidates, keys, events = fixture()
    # Candidate IDs deliberately collide across generators; blind IDs drive the join.
    events[0]["result"] = scored(1)
    events.append({"blind_id": "i1-A", "repetition": 1, "phase": "pilot", "status": "completed", "result": scored(1)})
    candidates[0]["checks"] = [{"status": "reprovado"}, {"status": "nao_verificavel"}]
    result = summarize_results(candidates, keys, events, bootstrap_samples=100)
    assert result["valid_results"] == 18
    assert result["document_count"] == 2
    assert result["models"][0]["model_id"] == "gen-a"
    assert result["models"][0]["mean"] == pytest.approx(4)
    assert result["models"][0]["acceptable_count"] == 1
    assert result["models"][0]["objective_failure_count"] == 1
    assert result["responses"][0]["scores"]["fidelidade"] == 4


def test_cluster_bootstrap_preserves_generator_pairs_and_repeated_documents():
    candidates, keys, events = fixture()
    result = summarize_results(candidates, keys, events, bootstrap_samples=1000, seed=22)
    assert result["bootstrap_unit"] == "document_cluster"
    pair = result["pairwise_differences"][0]
    assert pair["mean_difference"] == pytest.approx(1)
    assert pair["ci95"] == pytest.approx([1, 1])
    assert not pair["includes_zero"]
    assert result == summarize_results(candidates, keys, events, bootstrap_samples=1000, seed=22)


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "bad-score", "wrong-judge", "bad-key", "unpaired"])
def test_incomplete_or_mismatched_production_cannot_generate_ranking(corruption):
    candidates, keys, events = fixture()
    if corruption == "missing":
        events.pop()
    elif corruption == "duplicate":
        events.append(copy.deepcopy(events[0]))
    elif corruption == "bad-score":
        events[0]["result"]["correcao"]["nota"] = True
    elif corruption == "wrong-judge":
        events[0]["judge_model"] = "other-judge"
    elif corruption == "bad-key":
        keys[0]["id_item"] = "wrong"
    elif corruption == "unpaired":
        candidates = candidates[:-1]
        keys = keys[:-1]
        events = events[:-3]
    with pytest.raises(ValueError):
        summarize_results(candidates, keys, events, bootstrap_samples=10)


def calibration_fixture():
    reference, events = [], []
    for index, value in enumerate([1, 2, 3, 4, 5, 2, 4]):
        blind_id = f"holdout-{index}"
        reference.append({"blind_id": blind_id, "split": "validation", "result": scored(value)})
        for repetition in [1, 2, 3]:
            events.append({"blind_id": blind_id, "repetition": repetition, "phase": "pilot", "status": "completed", "result": scored(value)})
    reference.append({"blind_id": "dev-1", "split": "development", "result": scored(1)})
    for repetition in [1, 2, 3]:
        events.append({"blind_id": "dev-1", "repetition": repetition, "phase": "pilot", "status": "completed", "result": scored(5)})
    return reference, events


def test_calibration_uses_validation_only_and_scores_have_ordinal_agreement():
    reference, events = calibration_fixture()
    result = calibration_metrics(reference, events)
    assert result["passed"]
    assert result["validation_count"] == 7
    assert result["spearman"] == pytest.approx(1)
    assert result["median_qwk"] == pytest.approx(1)
    assert result["mae"] == 0
    assert "IA" in result["reference_type"]


def test_undefined_agreement_cannot_pass_even_when_mae_is_zero():
    reference, events = calibration_fixture()
    for row in reference:
        row["result"] = scored(5)
    for row in events:
        row["result"] = scored(5)
    result = calibration_metrics(reference, events)
    assert result["mae"] == 0
    assert result["spearman"] is None
    assert result["median_qwk"] is None
    assert not result["passed"]


def test_missing_validation_results_are_blocked():
    reference, events = calibration_fixture()
    result = calibration_metrics(reference, events[1:])
    assert result["status"] == "blocked"
    assert result["missing_blind_ids"] == ["holdout-0"]


def test_blocked_reports_never_invent_scores_and_distinguish_liability(tmp_path):
    paths = write_reports(
        tmp_path,
        summary=None,
        calibration=None,
        execution={"status": "blocked", "known_cost_usd": 0, "estimated_liability_usd": 0.5, "cost_usd": 0.5},
        context={
            "blockers": ["Contratos originais ausentes."], "dataset_revision": "fixed-sha",
            "candidate_count": 350, "item_count": 50, "task_count": 25, "document_count": 46,
        },
    )
    assert [path.name for path in paths] == ["relatorio_avaliacao.md", "resultados_modelos.md"]
    report, condensed = [path.read_text() for path in paths]
    assert "Contratos originais ausentes." in report
    assert "US$0,000000" in report
    assert "US$0,500000" in report
    assert "não confirmação de cobrança" in report
    assert "sem ranking final" in condensed
    assert "Nenhum modelo foi ordenado" in condensed
    assert "| Identidades preservadas; avaliação pendente | 0 | —" in condensed


def test_final_report_requires_approved_calibration(tmp_path):
    candidates, keys, events = fixture()
    summary = summarize_results(candidates, keys, events, bootstrap_samples=10)
    paths = write_reports(tmp_path, summary=summary, calibration={"passed": False}, execution={}, context={})
    assert "sem ranking final" in paths[1].read_text()
    assert "gen-a" not in paths[1].read_text()


def test_complete_reports_contain_generator_table_and_descriptive_breakdowns(tmp_path):
    candidates, keys, events = fixture()
    summary = summarize_results(candidates, keys, events, bootstrap_samples=100)
    reference, pilot = calibration_fixture()
    calibration = calibration_metrics(reference, pilot)
    paths = write_reports(
        tmp_path, summary=summary, calibration=calibration,
        execution={"known_cost_usd": 0.18, "estimated_liability_usd": 0, "cost_usd": 0.18},
        context={"tests_summary": "Verificações offline aprovadas."},
    )
    report, condensed = [path.read_text() for path in paths]
    assert "Estado: Concluída" in report
    assert "| gen-a | 3 | 4,00 |" in condensed
    assert "## Por tarefa" in condensed
    assert "## Por dificuldade" in condensed
    assert "## Diferenças pareadas" in condensed
    assert "referência de IA" in report
    assert "US$0,180000" in report
