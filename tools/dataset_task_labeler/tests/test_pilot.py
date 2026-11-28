from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from conftest import build_dataset, fake_config

from dataset_task_labeler.config import LabelerConfig, load_config, save_config
from dataset_task_labeler.families import group_families, split_by_family
from dataset_task_labeler.metrics import cohen_kappa, macro, task_metrics
from dataset_task_labeler.pilot import (
    adjudicate,
    apply_decision,
    evaluate_gold,
    load_predictions,
    pipeline_mask,
    quality_gate,
    run_pilot,
)
from dataset_task_labeler.taxonomy import TASK_NAMES


def _write_labels(path: Path, labels: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", *TASK_NAMES, "notas"])
        for key, mask in sorted(labels.items()):
            writer.writerow([key, *mask, ""])


@pytest.fixture
def pilot_dir(tmp_path: Path) -> tuple[Path, LabelerConfig]:
    root = build_dataset(tmp_path / "dataset", train_shards=3, rows_per_shard=30, markers={3: "⟦uncertain⟧"})
    config = fake_config(root, tmp_path, train_rows=90)
    work_dir = tmp_path / "work"
    save_config(config, work_dir)
    loaded = run_pilot(work_dir, config)
    assert set(loaded) == {"samples", "sweep", "candidates", "review", "annotation", "report"}
    return work_dir, config


def _entries(work_dir: Path) -> list[dict]:
    return json.loads((work_dir / "pilot" / "phases" / "annotation.json").read_text())["entries"]


def test_pilot_builds_benchmarks_and_annotation_package(pilot_dir: tuple[Path, LabelerConfig]) -> None:
    work_dir, config = pilot_dir
    annotation = work_dir / "pilot" / "annotation"
    entries = _entries(work_dir)
    assert len({entry["sample_id"] for entry in entries}) == len(entries) >= config.pilot.annotation_docs
    assert {entry["split"] for entry in entries} == {"calibration", "test"}
    assert len({entry["stratum"] for entry in entries if entry["origin"] == "core"}) == 3
    for entry in entries:
        assert (annotation / "docs" / f"{entry['sample_id']}.txt").exists()
    with (annotation / "annotator_A.csv").open() as handle:
        header = next(csv.reader(handle))
    assert header == ["sample_id", *TASK_NAMES, "notas"]
    report = json.loads((work_dir / "pilot" / "phases" / "report.json").read_text())
    for name in config.pilot.candidates:
        row = report["candidates"][name]
        assert row["throughput"]["docs"] == config.pilot.benchmark_rows
        assert row["estimate"]["complete"] is True
    sweep = json.loads((work_dir / "pilot" / "phases" / "sweep.json").read_text())
    assert set(sweep["best"]) == {"fake-primary"}
    assert (work_dir / "pilot" / "report.md").read_text().startswith("# Relatório do piloto")


def test_gold_that_matches_a_candidate_selects_it_and_opens_the_gate(pilot_dir: tuple[Path, LabelerConfig]) -> None:
    work_dir, config = pilot_dir
    assert quality_gate(work_dir, config)[0] is False
    phases = work_dir / "pilot" / "phases"
    candidates = json.loads((phases / "candidates.json").read_text())
    review = json.loads((phases / "review.json").read_text())
    chosen = config.pilot.candidates[0]
    predictions = load_predictions(candidates[chosen]["predictions"])
    reference = load_predictions(review[config.pilot.review_candidates[0]]["predictions"])
    gold = {entry["sample_id"]: pipeline_mask(predictions[entry["input_id"]], reference.get(entry["input_id"])) for entry in _entries(work_dir)}
    gold_path = work_dir / "gold.csv"
    _write_labels(gold_path, gold)
    decision = evaluate_gold(work_dir, config, gold_path)
    assert decision["passed"] is True
    assert decision["evaluations"][chosen]["test"]["macro_precision"] == pytest.approx(1.0)
    assert decision["chosen"] in config.pilot.candidates
    updated = apply_decision(work_dir, config, decision)
    assert load_config(work_dir).primary == updated.primary
    assert quality_gate(work_dir, updated)[0] is True


def test_gold_that_matches_no_candidate_keeps_the_gate_closed(pilot_dir: tuple[Path, LabelerConfig]) -> None:
    work_dir, config = pilot_dir
    gold = {entry["sample_id"]: "1" * 25 for entry in _entries(work_dir)}
    gold_path = work_dir / "gold.csv"
    _write_labels(gold_path, gold)
    decision = evaluate_gold(work_dir, config, gold_path)
    assert decision["passed"] is False
    assert quality_gate(work_dir, config) == (False, "nenhuma configuração atingiu as metas de precisão e recall do piloto")


def test_adjudication_merges_agreements_and_resolutions(pilot_dir: tuple[Path, LabelerConfig]) -> None:
    work_dir, _config = pilot_dir
    keys = [entry["sample_id"] for entry in _entries(work_dir)][:3]
    first = {key: "0" * 25 for key in keys}
    second = dict(first)
    second[keys[0]] = "1" + "0" * 24
    a, b = work_dir / "A.csv", work_dir / "B.csv"
    _write_labels(a, first)
    _write_labels(b, second)
    result = adjudicate(work_dir, a, b)
    assert result["disagreements"] == 1
    adjudication = Path(result["adjudication"])
    rows = list(csv.DictReader(adjudication.open()))
    assert rows == [{"sample_id": keys[0], "task": "definition", "A": "0", "B": "1", "final": ""}]
    rows[0]["final"] = "1"
    with adjudication.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    finished = adjudicate(work_dir, a, b, resolved=adjudication)
    gold = {row["sample_id"]: "".join(row[name] for name in TASK_NAMES) for row in csv.DictReader(Path(finished["gold"]).open())}
    assert gold[keys[0]] == "1" + "0" * 24 and gold[keys[1]] == "0" * 25


def test_pipeline_mask_uses_review_only_for_uncertain_positions() -> None:
    primary = {"status": "ok", "mask": "21" + "0" * 23}
    reference = {"status": "ok", "mask": "10" + "1" * 23}
    assert pipeline_mask(primary, reference) == "11" + "0" * 23
    assert pipeline_mask(primary, reference, review=False) == "01" + "0" * 23
    assert pipeline_mask({"status": "long"}, {"status": "ok", "mask": "2" + "1" * 24}) == "0" + "1" * 24
    assert pipeline_mask({"status": "error"}, reference) is None


def test_families_group_rewrites_and_split_keeps_them_together() -> None:
    documents = {
        "a": "José Carlos Mariátegui escreveu Sete Ensaios em 1928 sobre o Peru e Lima.",
        "b": "Guia: Mariátegui, Sete Ensaios (1928), Peru, Lima e o materialismo de José Carlos.",
        "c": "A Floresta Amazônica cobre Brasil, Peru e Colômbia desde 1500 segundo Humboldt.",
        "d": "O samba carioca nasceu no Rio de Janeiro com Donga e Pixinguinha em 1917.",
    }
    families = group_families(documents)
    assert families["a"] == families["b"]
    assert len({families["a"], families["c"], families["d"]}) == 3
    splits = split_by_family(families, calibration_fraction=0.5, seed=1)
    assert splits["a"] == splits["b"]


def test_metrics_and_kappa() -> None:
    gold = {"x": "1" + "0" * 24, "y": "1" * 2 + "0" * 23}
    predicted = {"x": "1" + "0" * 24, "y": "1" + "0" * 24}
    metrics = task_metrics(gold, predicted, ["x", "y"])
    assert metrics[0].precision == 1.0 and metrics[0].recall == 1.0
    assert metrics[1].precision is None and metrics[1].recall == 0.0
    assert macro(metrics, "recall") == pytest.approx(0.5)
    assert cohen_kappa(["1", "0", "1", "0"], ["1", "0", "1", "0"]) == 1.0
    assert cohen_kappa(["1", "0"], ["0", "1"]) == pytest.approx(-1.0)


def test_cli_run_requires_the_gate_and_reports_progress(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from dataset_task_labeler.cli import app

    root = build_dataset(tmp_path / "dataset")
    config = fake_config(root, tmp_path, train_rows=48)
    work_dir = tmp_path / "work"
    save_config(config, work_dir)
    runner = CliRunner()
    blocked = runner.invoke(app, ["run", "--work-dir", str(work_dir)])
    assert blocked.exit_code == 2
    done = runner.invoke(app, ["run", "--work-dir", str(work_dir), "--skip-quality-gate"])
    assert done.exit_code == 0, done.output
    assert "completed" in done.output
    status = runner.invoke(app, ["status", "--work-dir", str(work_dir)])
    assert status.exit_code == 0 and "48/48" in status.output.replace(".", "")
    exported = runner.invoke(app, ["export", "--work-dir", str(work_dir), "--workers", "1"])
    assert exported.exit_code == 0, exported.output
    assert (work_dir / "export" / "task_labels_manifest.json").exists()


def test_rich_progress_renders_in_a_terminal() -> None:
    import io

    from rich.console import Console

    from dataset_task_labeler.progress import RichRunUI

    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=True, width=160)
    snapshot = {
        "stage": "primary",
        "stage_label": "primária",
        "stage_total": 5_908_023,
        "stage_done": 12_345,
        "target_rows": 5_908_040,
        "finalized_rows": 12_000,
        "review_rows": 345,
        "error_rows": 0,
        "docs_per_second": 14.2,
        "eta_seconds": 400_000.0,
    }
    with RichRunUI(console) as ui:
        ui.update(snapshot)
        ui.log("mensagem")
        ui.progress.refresh()
        # Dumb terminals defer Live output until exit; render this snapshot
        # explicitly before switching stages so the assertion is deterministic.
        console.print(ui.progress.get_renderable())
        ui.update({**snapshot, "stage": "review", "stage_label": "revisão", "stage_total": 300, "stage_done": 3})
        ui.progress.refresh()
    output = buffer.getvalue()
    assert "12.345/5.908.023" in output and "revisão" in output
