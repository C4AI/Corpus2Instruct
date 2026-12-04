from __future__ import annotations

import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from model_eval_blind import analysis, cli, core, judge
from model_eval_blind.tests.test_core import _fixture, _scores


@pytest.fixture(autouse=True)
def no_real_api_or_credentials(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("O teste tentou criar um cliente real ou acessar credenciais.")

    monkeypatch.setattr(judge, "_make_client", forbidden)


def _command(data_dir: Path, *args: str) -> list[str]:
    return ["--data-dir", str(data_dir), "--env-file", str(data_dir / "never-read.env"), *args]


def _grade_from_payload(payload: dict) -> int:
    # A deterministic, varying score creates a non-degenerate holdout without
    # consulting model identities or leaking local blind IDs to the client.
    return 1 + sum(map(ord, payload["exemplo"]["instrucao"])) % 5


class OfflineClient:
    def __init__(self):
        self.responses = self
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        payload = json.loads(kwargs["input"][1]["content"])
        result = _scores()
        grade = _grade_from_payload(payload)
        for criterion in core.CRITERIA:
            result[criterion]["nota"] = grade
        result["veredito"] = "aceitavel" if grade >= 4 else "inaceitavel"
        return SimpleNamespace(
            id=f"response-offline-{self.calls}", model=judge.MODEL,
            status="completed", output=[], output_text=json.dumps(result),
            usage=SimpleNamespace(
                input_tokens=100, output_tokens=80,
                input_tokens_details=SimpleNamespace(cached_tokens=0),
                output_tokens_details=SimpleNamespace(reasoning_tokens=20),
            ),
        )


@pytest.fixture(scope="module")
def complete_offline_snapshot(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("complete-offline-cli")
    _, keys, _, provenance_path, key_path = _fixture(data_dir, count=50)
    candidates, _ = core.prepare_dataset(data_dir, provenance_path, key_path)
    reference = core.create_sample(candidates, keys, data_dir / "reference")
    by_id = {row["blind_id"]: row for row in candidates}
    for row in reference:
        result = _scores()
        grade = _grade_from_payload(json.loads(judge.build_request(by_id[row["blind_id"]])["input"][1]["content"]))
        for criterion in core.CRITERIA:
            result[criterion]["nota"] = grade
        result["veredito"] = "aceitavel" if grade >= 4 else "inaceitavel"
        row["result"] = result
    core.write_jsonl(data_dir / "reference" / "reference.jsonl", reference)
    client = OfflineClient()
    # Patch only client construction. Preparation, runner ledger, calibration
    # gate, full evaluation, and report validation execute their real code.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(judge, "_make_client", lambda _env: client)
        assert cli.main(_command(data_dir, "pilot", "--split", "development", "--budget-usd", "10")) == 0
        assert client.calls == 30
        assert cli.main(_command(data_dir, "pilot", "--budget-usd", "10")) == 0
        assert client.calls == 150
        assert cli.main(_command(data_dir, "run", "--budget-usd", "10")) == 0
    assert client.calls == 1200
    return data_dir


def test_prepare_without_provenance_stops_before_download_or_client(tmp_path, monkeypatch, capsys):
    def forbidden(*_args):
        pytest.fail("Não deve baixar a chave sem os contratos originais.")

    monkeypatch.setattr(cli, "download_key", forbidden)
    assert cli.main(_command(tmp_path, "prepare")) == 2
    assert "Contratos originais ausentes" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_pilot_with_unannotated_reference_stops_before_runner(tmp_path, monkeypatch, capsys):
    _, keys, _, provenance_path, key_path = _fixture(tmp_path, count=50)
    candidates, _ = core.prepare_dataset(tmp_path, provenance_path, key_path)
    core.create_sample(candidates, keys, tmp_path / "reference")
    monkeypatch.setattr(judge, "run_evaluations", lambda *_args, **_kwargs: pytest.fail("O piloto não deve iniciar sem referência completa."))
    assert cli.main(_command(tmp_path, "pilot", "--budget-usd", "10")) == 2
    assert "Complete e congele" in capsys.readouterr().err
    assert not (tmp_path / "runs" / "sol-v1" / "reference_freeze.json").exists()


@pytest.mark.parametrize("calibration", [None, {"passed": False}, {"passed": True, "candidates_hash": "outdated"}])
def test_full_requires_approved_matching_calibration(tmp_path, monkeypatch, calibration):
    _, _, _, provenance_path, key_path = _fixture(tmp_path)
    core.prepare_dataset(tmp_path, provenance_path, key_path)
    if calibration is not None:
        core.write_json(tmp_path / "runs" / "sol-v1" / "calibration.json", calibration)
    monkeypatch.setattr(judge, "run_evaluations", lambda *_args, **_kwargs: pytest.fail("A avaliação não deve iniciar sem calibração válida."))
    assert cli.main(_command(tmp_path, "run", "--budget-usd", "10")) == 2


def test_report_without_results_writes_both_markdown_files_without_grades(tmp_path):
    report_dir = tmp_path / "reports"
    assert cli.main(_command(tmp_path / "absent-data", "report", "--report-dir", str(report_dir))) == 0
    report = (report_dir / "relatorio_avaliacao.md").read_text()
    condensed = (report_dir / "resultados_modelos.md").read_text()
    assert "sem ranking final" in report
    assert "US$0,000000" in report
    assert "Contratos e variantes" in report
    assert "Nenhum modelo foi ordenado" in condensed
    assert "Traços indicam resultado indisponível, não nota zero" in condensed


def test_report_quotes_disclosures_and_rubric_history(tmp_path):
    run_root = tmp_path / "data" / "runs" / "sol-v1"
    run_root.mkdir(parents=True)
    core.write_json(run_root / "disclosures.json", {"disclosures": ["O anotador viu linhas da chave de um item."]})
    report_dir = tmp_path / "reports"
    assert cli.main(_command(tmp_path / "data", "report", "--report-dir", str(report_dir))) == 0
    report = (report_dir / "relatorio_avaliacao.md").read_text()
    assert "## Desvios do plano e divulgações" in report
    assert "- O anotador viu linhas da chave de um item." in report
    assert all(version in report for version, _ in judge.RUBRIC_HISTORY)
    assert judge.RUBRIC_HISTORY[-1][0] == judge.RUBRIC_VERSION


@pytest.mark.parametrize("content", [{"disclosures": [""]}, {"disclosures": "texto solto"}])
def test_report_rejects_malformed_disclosures(tmp_path, content):
    run_root = tmp_path / "runs" / "sol-v1"
    run_root.mkdir(parents=True)
    core.write_json(run_root / "disclosures.json", content)
    assert cli.main(_command(tmp_path, "report", "--report-dir", str(tmp_path / "reports"))) == 2
    assert not (tmp_path / "reports").exists()


def test_full_offline_flow_reports_actual_counts_without_double_counting_started_events(complete_offline_snapshot, tmp_path, monkeypatch):
    captured = {}
    real_write = analysis.write_reports

    def capture(*args, **kwargs):
        captured.update(kwargs)
        return real_write(*args, **kwargs)

    monkeypatch.setattr(analysis, "write_reports", capture)
    assert cli.main(_command(complete_offline_snapshot, "report", "--report-dir", str(tmp_path))) == 0
    execution = captured["execution"]
    assert execution["status"] == "complete"
    assert execution["total_calls"] == 1200
    assert execution["valid_results"] == 1050
    assert execution["known_cost_usd"] == pytest.approx(1.2)
    assert execution["estimated_liability_usd"] == 0
    assert execution["usage"] == {"input_tokens": 120_000, "output_tokens": 96_000, "reasoning_tokens": 24_000}
    assert captured["summary"]["candidate_count"] == 350
    assert captured["summary"]["model_count"] == 7
    assert all(model["n_items"] == 50 for model in captured["summary"]["models"])
    assert "Estado: Concluída" in (tmp_path / "resultados_modelos.md").read_text()
    report = (tmp_path / "relatorio_avaliacao.md").read_text()
    assert "US$1,200000" in report
    assert "Custo médio observado: US$0,001000 por chamada, em 1200 chamadas registradas." in report
    assert "Nesse ritmo" not in report
    assert f"| Versão da rubrica | {judge.RUBRIC_VERSION} |" in report
    assert "| Critério | Kappa quadrático na validação |" in report and "| portugues |" in report
    assert "| development/" in report and "| pilot | 120 |" in report and "| full | 1050 |" in report


@pytest.mark.parametrize("corruption", [
    "calibration-candidate-hash", "calibration-metrics", "calibration-malformed-metric", "reference", "pilot-events",
    "full-candidate-hash", "judge-config", "current-judge-fingerprint", "prepared-candidates",
])
def test_report_rejects_stale_complete_results_without_revealing_a_ranking(complete_offline_snapshot, tmp_path, monkeypatch, corruption):
    data_dir = tmp_path / "copied-data"
    shutil.copytree(complete_offline_snapshot, data_dir)
    # Preparation deliberately records absolute source paths. Relocate those
    # links together with the synthetic snapshot before changing a run artifact.
    prepared_path = data_dir / "prepared" / "manifest.json"
    prepared = json.loads(prepared_path.read_text())
    for field in ("key_path", "provenance_path"):
        prepared[field] = str(data_dir / Path(prepared[field]).relative_to(complete_offline_snapshot))
    core.write_json(prepared_path, prepared)
    run_root = data_dir / "runs" / "sol-v1"
    if corruption.startswith("calibration-"):
        path = run_root / "calibration.json"
        value = json.loads(path.read_text())
        if corruption == "calibration-candidate-hash":
            value["candidates_hash"] = "outdated"
        elif corruption == "calibration-malformed-metric":
            value["spearman"] = "outdated"
        else:
            value["spearman"] = 0.123
        core.write_json(path, value)
    elif corruption == "reference":
        path = data_dir / "reference" / "reference.jsonl"
        rows = core.read_jsonl(path)
        rows[0]["result"]["correcao"]["nota"] = 1 if rows[0]["result"]["correcao"]["nota"] != 1 else 2
        core.write_jsonl(path, rows)
    elif corruption == "pilot-events":
        path = run_root / "pilot" / "events.jsonl"
        rows = core.read_jsonl(path)
        next(row for row in rows if row["status"] == "completed")["result"]["portugues"]["justificativa"] += " Alteração posterior."
        core.write_jsonl(path, rows)
    elif corruption == "full-candidate-hash":
        path = run_root / "full" / "run_manifest.json"
        value = json.loads(path.read_text())
        value["candidates_hash"] = "outdated"
        core.write_json(path, value)
    elif corruption == "judge-config":
        path = run_root / "full" / "config.json"
        value = json.loads(path.read_text())
        value["rubric_hash"] = "outdated"
        core.write_json(path, value)
    elif corruption == "current-judge-fingerprint":
        monkeypatch.setattr(judge, "RUBRIC", judge.RUBRIC + "\nUma nova versão da rubrica.")
    elif corruption == "prepared-candidates":
        path = data_dir / "prepared" / "candidates.jsonl"
        rows = core.read_jsonl(path)
        rows[0]["sanitizations"] += 1
        core.write_jsonl(path, rows)
        prepared["candidates_hash"] = core.digest_json(rows)
        core.write_json(prepared_path, prepared)
    report_dir = tmp_path / "report"
    assert cli.main(_command(data_dir, "report", "--report-dir", str(report_dir))) == 0
    condensed = (report_dir / "resultados_modelos.md").read_text()
    assert "sem ranking final" in condensed
    assert "Nenhum modelo foi ordenado" in condensed
    assert "generator-0" not in condensed
    assert "| Identidades preservadas; avaliação pendente | 0 | —" in condensed
