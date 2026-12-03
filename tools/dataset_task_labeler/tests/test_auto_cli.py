from pathlib import Path

from click import unstyle
from typer.testing import CliRunner

from dataset_task_labeler.cli import app


def test_annotation_cli_runs_a_limited_resumable_sample(monkeypatch, tmp_path: Path) -> None:
    from dataset_task_labeler import auto_annotation

    calls = []

    def annotate(work_dir, settings, **kwargs):
        calls.append((work_dir, settings, kwargs["max_docs"]))
        return {
            "completed_documents": 3,
            "total_documents": 410,
            "cost_usd": 0.4,
            "budget_usd": settings.budget_usd,
            "status": "partial",
        }

    monkeypatch.setattr(auto_annotation, "run_auto_annotation", annotate)
    result = CliRunner().invoke(app, [
        "auto-annotate", "--work-dir", str(tmp_path), "--max-docs", "3", "--budget-usd", "100",
    ])
    assert result.exit_code == 0, result.output
    assert calls[0][0] == tmp_path
    assert calls[0][1].budget_usd == 100
    assert calls[0][2] == 3
    assert "3/410" in unstyle(result.output)


def test_annotation_cli_reports_budget_stop(monkeypatch, tmp_path: Path) -> None:
    from dataset_task_labeler import auto_annotation

    monkeypatch.setattr(auto_annotation, "run_auto_annotation", lambda *_args, **_kwargs: {
        "completed_documents": 10,
        "total_documents": 410,
        "cost_usd": 1.0,
        "budget_usd": 1.0,
        "status": "budget_exhausted",
    })
    result = CliRunner().invoke(app, ["auto-annotate", "--work-dir", str(tmp_path), "--budget-usd", "1"])
    assert result.exit_code == 3
    assert "budget_exhausted" in result.output


def test_pilot_rejects_mixing_human_and_automatic_references(tmp_path: Path) -> None:
    work_dir = tmp_path / "not-created"
    result = CliRunner().invoke(app, [
        "pilot", "--work-dir", str(work_dir), "--gold", "gold.csv", "--auto-reference", "reference.jsonl",
    ])
    assert result.exit_code == 2
    assert "mutuamente exclusivos" in result.output
    assert not work_dir.exists()
