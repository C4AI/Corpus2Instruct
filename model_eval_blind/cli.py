"""Standalone CLI: local preparation, blinded calibration, online judging and reports."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from .core import (
    DEFAULT_ANNOTATOR, ROOT, InputError, create_sample, digest_json, download_key, load_blind_dataset,
    load_key, load_prepared, prepare_dataset, read_jsonl, validate_reference, write_json,
)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise InputError(f"Falta um arquivo JSON válido: {path.name}.") from error


def _paths(args: argparse.Namespace) -> tuple[Path, Path]:
    return args.data_dir.resolve(), args.data_dir.resolve() / "runs" / args.run_name


def _run_dirs(run_root: Path) -> dict[str, Path]:
    """Every judge run of this evaluation, keyed by its report label."""

    directories = {}
    development = run_root / "development"
    if development.is_dir():
        for directory in sorted(path for path in development.iterdir() if path.is_dir()):
            directories[f"development/{directory.name}"] = directory
    for phase in ("pilot", "full"):
        if (run_root / phase).is_dir():
            directories[phase] = run_root / phase
    return directories


def _audited_cost(directory: Path) -> float:
    """Conservative spend of one run directory, reconstructed from its ledger."""

    from .judge import audit_run

    if not (directory / "config.json").exists():
        return 0.0
    try:
        return float(audit_run(directory)["cost_usd"])
    except (ValueError, OSError) as error:
        raise InputError("Não foi possível auditar o custo de uma execução anterior.") from error


def _context(args: argparse.Namespace, *, blockers: list[str] | None = None) -> dict:
    from . import __version__
    from .judge import RUBRIC_HISTORY, judge_fingerprint

    data_dir, run_root = _paths(args)
    context = {
        "blockers": blockers or [], "judge_model": "gpt-6.2-sol",
        "tests_summary": getattr(args, "tests_summary", "") or "Execute pytest model_eval_blind/tests para verificar esta implementação.",
    }
    context.update({
        "pipeline_version": __version__, "judge_configuration": judge_fingerprint(), "run_name": args.run_name,
        "rubric_history": [list(entry) for entry in RUBRIC_HISTORY],
    })
    # Run-specific deviations from the plan, written by the operator and quoted verbatim.
    disclosures = run_root / "disclosures.json"
    if disclosures.exists():
        notes = _read_json(disclosures).get("disclosures", [])
        if not isinstance(notes, list) or not all(isinstance(note, str) and note.strip() for note in notes):
            raise InputError("disclosures.json deve conter uma lista de textos em 'disclosures'.")
        context["disclosures"] = notes
    try:
        items, rows, manifest = load_blind_dataset(data_dir)
        context.update({
            "dataset_revision": manifest["revision"], "candidate_count": len(rows),
            "item_count": len(items), "task_count": len({item["tarefa"] for item in items}),
            "document_count": len({digest_json(item["documento"]) for item in items}),
            "model_count": len(items[0]["saidas"]) if items else 0,
        })
    except (InputError, ValueError):
        context["blockers"].append("Dataset local não disponível ou inválido.")
    sample_manifest = data_dir / "reference" / "sample_manifest.json"
    if sample_manifest.exists():
        context["annotator"] = _read_json(sample_manifest).get("annotator", "codex")
    replay_manifest = data_dir / "private" / "replay_manifest.json"
    prepared_manifest = data_dir / "prepared" / "manifest.json"
    if prepared_manifest.exists():
        context["provenance_kind"] = _read_json(prepared_manifest).get("provenance_kind", "original")
    if context.get("provenance_kind") == "replay" and replay_manifest.exists():
        replay = _read_json(replay_manifest)
        context["replay"] = {
            key: replay.get(key) for key in (
                "spec", "planned_pairs", "matched_slots", "matched_documents", "provenance_rows",
                "verified_fields", "unavailable", "plan_hash", "generator_system_prompt_sha256", "pool_shard",
            )
        }
    return context


def _validate_phase(directory: Path, candidates: list[dict], phase: str) -> tuple[dict, list[dict]]:
    from .judge import audit_run, judge_fingerprint, request_hash

    config = _read_json(directory / "config.json")
    manifest = _read_json(directory / "run_manifest.json")
    events = read_jsonl(directory / "events.jsonl")
    try:
        audit_run(directory)
    except (ValueError, OSError) as error:
        raise InputError("O manifesto não corresponde ao histórico auditável de chamadas e custos.") from error
    if config.get("phase") != phase or config.get("repetitions") != 3 or any(
        config.get(key) != value for key, value in judge_fingerprint().items()
    ):
        raise InputError("A configuração do juiz mudou entre calibração, produção ou relatório.")
    candidate_hash = digest_json(sorted(candidates, key=lambda row: row["blind_id"]))
    if config.get("candidates_hash") != candidate_hash or manifest.get("candidates_hash") != candidate_hash:
        raise InputError("Os resultados não correspondem às entradas preparadas atuais.")
    if manifest.get("status") != "complete" or manifest.get("valid_results") != len(candidates) * 3:
        raise InputError("Faltam três resultados válidos por saída nesta fase.")
    expected = {row["blind_id"]: request_hash(row) for row in candidates}
    for event in events:
        if event.get("phase") != phase or event.get("judge_model") != "gpt-6.2-sol" or expected.get(event.get("blind_id")) != event.get("request_hash"):
            raise InputError("Um resultado não corresponde à requisição cega registrada.")
    return manifest, events


def _split(reference: list[dict], candidates: list[dict], split: str) -> list[dict]:
    selected = {row["blind_id"] for row in reference if row["split"] == split}
    return [row for row in candidates if row["blind_id"] in selected]


def _approved_calibration(args: argparse.Namespace, candidates: list[dict], prepared: dict, run_root: Path) -> tuple[dict, dict]:
    from .analysis import calibration_metrics

    calibration = _read_json(run_root / "calibration.json")
    if not calibration.get("passed") or calibration.get("candidates_hash") != prepared["candidates_hash"]:
        raise InputError("A avaliação completa exige calibração aprovada para estas entradas.")
    reference_path = args.reference or args.data_dir.resolve() / "reference" / "reference.jsonl"
    reference, reference_hash = validate_reference(reference_path, candidates)
    frozen = _read_json(run_root / "reference_freeze.json")
    if reference_hash != calibration.get("reference_hash") or reference_hash != frozen.get("reference_hash") or digest_json(frozen.get("reference")) != reference_hash:
        raise InputError("A referência foi alterada após o início do piloto.")
    pilot_manifest, pilot_events = _validate_phase(run_root / "pilot", _split(reference, candidates, "validation"), "pilot")
    if digest_json(pilot_events) != calibration.get("pilot_events_hash") or digest_json(pilot_manifest) != calibration.get("pilot_manifest_hash"):
        raise InputError("Os registros do piloto foram alterados após a calibração.")
    actual = calibration_metrics(reference, pilot_events)
    if not actual.get("passed") or any(calibration.get(key) != value for key, value in actual.items()):
        raise InputError("As métricas de calibração não correspondem às avaliações registradas.")
    return calibration, pilot_manifest


def prepare(args: argparse.Namespace) -> int:
    data_dir, _ = _paths(args)
    provenance = args.provenance or data_dir / "private" / "provenance.jsonl"
    if not provenance.is_file():
        raise InputError("Contratos originais ausentes. Forneça --provenance ou execute replay-provenance; o comando report gera o diagnóstico sem chamadas pagas.")
    key_path = download_key(data_dir, args.env_file)
    _, manifest = prepare_dataset(data_dir, provenance, key_path)
    print(f"Preparados {manifest['candidate_count']} exemplos cegos, {manifest['document_count']} documentos ({manifest['provenance_kind']}).")
    return 0


def import_provenance(args: argparse.Namespace) -> int:
    from .import_provenance import import_from_runs

    data_dir, _ = _paths(args)
    items, _, _ = load_blind_dataset(data_dir)
    key_path = download_key(data_dir, args.env_file)
    destination = args.destination or data_dir / "private" / "provenance.jsonl"
    import_from_runs(args.runs_index, key_path, items, destination)
    print(f"Proveniência original importada: {destination}")
    return 0


def replay_provenance(args: argparse.Namespace) -> int:
    from .replay_provenance import reconstruct

    data_dir, _ = _paths(args)
    key_path = download_key(data_dir, args.env_file)
    destination = args.destination or data_dir / "private" / "provenance.jsonl"
    report = reconstruct(data_dir, args.env_file, key_path, destination, ROOT.parent)
    print(
        f"Plano reconstruído: {report['planned_pairs']} pares; {report['matched_slots']} slots e "
        f"{report['provenance_rows']} saídas conferidos (documento, tarefa e dificuldade). {destination}"
    )
    return 0


def sample(args: argparse.Namespace) -> int:
    data_dir, _ = _paths(args)
    candidates, _ = load_prepared(data_dir)
    items, _, _ = load_blind_dataset(data_dir)
    keys = load_key(data_dir / "private" / "chave" / "chave_modelos.csv", items)
    create_sample(candidates, keys, data_dir / "reference", annotator=args.annotator)
    print("Amostra criada: 10 saídas de desenvolvimento e 40 de validação. Complete reference.jsonl sem consultar a chave ou o juiz.")
    return 0


def _freeze_reference(run_root: Path, reference: list[dict], reference_hash: str) -> None:
    path = run_root / "reference_freeze.json"
    if path.exists():
        if _read_json(path).get("reference_hash") != reference_hash:
            raise InputError("A referência mudou após o início do piloto; use uma nova execução.")
        return
    write_json(path, {
        "reference_hash": reference_hash, "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference": reference, "reference_type": "AI-generated annotation",
        "annotator": reference[0].get("annotator") if reference else None,
    })


def pilot(args: argparse.Namespace) -> int:
    from .analysis import calibration_metrics
    from .judge import judge_fingerprint, run_evaluations

    data_dir, run_root = _paths(args)
    candidates, prepared = load_prepared(data_dir)
    reference_path = args.reference or data_dir / "reference" / "reference.jsonl"
    reference, reference_hash = validate_reference(reference_path, candidates)
    _freeze_reference(run_root, reference, reference_hash)
    if args.split == "development":
        directory, phase, split = run_root / "development" / judge_fingerprint()["rubric_hash"][:12], "development", "development"
    else:
        directory, phase, split = run_root / "pilot", "pilot", "validation"
    # The calibration budget covers rubric development and validation together.
    spent_elsewhere = sum(
        _audited_cost(path) for label, path in _run_dirs(run_root).items()
        if label != "full" and path.resolve() != directory.resolve()
    )
    remaining = args.budget_usd - spent_elsewhere
    if remaining <= 0:
        raise InputError("O orçamento de calibração já foi consumido por execuções anteriores.")
    manifest = run_evaluations(
        _split(reference, candidates, split), directory, budget_usd=remaining,
        repetitions=3, concurrency=args.concurrency, env_file=args.env_file, phase=phase,
    )
    events = read_jsonl(directory / "events.jsonl") if (directory / "events.jsonl").exists() else []
    metrics = calibration_metrics(reference, events, split=split, phase=phase)
    metrics.update({
        "reference_hash": reference_hash, "candidates_hash": prepared["candidates_hash"],
        "pilot_events_hash": digest_json(events), "pilot_manifest_hash": digest_json(manifest),
    })
    if split == "development":
        metrics.update(informative_only=True, rubric_hash=judge_fingerprint()["rubric_hash"], passed=False)
        write_json(run_root / f"development_{directory.name}.json", metrics)
        print(f"Desenvolvimento: {manifest['status']}; métricas informativas gravadas (não aprovam o juiz).")
        return 0 if manifest["status"] == "complete" else 2
    write_json(run_root / "calibration.json", metrics)
    print(f"Piloto: {manifest['status']}; calibração {'aprovada' if metrics.get('passed') else 'não aprovada'}.")
    return 0 if manifest["status"] == "complete" and metrics.get("passed") else 2


def run(args: argparse.Namespace) -> int:
    from .judge import run_evaluations

    data_dir, run_root = _paths(args)
    candidates, prepared = load_prepared(data_dir)
    _approved_calibration(args, candidates, prepared, run_root)
    spent = sum(_audited_cost(path) for label, path in _run_dirs(run_root).items() if label != "full")
    if args.budget_usd <= spent:
        raise InputError("O orçamento total já foi consumido pela calibração.")
    manifest = run_evaluations(
        candidates, run_root / "full", budget_usd=args.budget_usd - spent,
        repetitions=3, concurrency=args.concurrency, env_file=args.env_file, phase="full",
    )
    print(f"Avaliação completa: {manifest['status']}.")
    return 0 if manifest["status"] == "complete" else 2


def report(args: argparse.Namespace) -> int:
    from .analysis import summarize_results, write_reports

    data_dir, run_root = _paths(args)
    blockers = []
    candidates = []
    try:
        candidates, prepared = load_prepared(data_dir)
    except (InputError, OSError):
        blockers.append("Contratos e variantes (originais ou reconstruídos e verificados) ainda não preparados; preparação estrita não concluída.")
    calibration = _read_json(run_root / "calibration.json") if (run_root / "calibration.json").exists() else None
    if not calibration or not calibration.get("passed"):
        blockers.append("Não existe calibração aprovada contra as anotações cegas de referência.")
    development = []
    for path in sorted(run_root.glob("development_*.json")) if run_root.is_dir() else []:
        record = _read_json(path)
        config = run_root / "development" / path.stem.removeprefix("development_") / "config.json"
        if config.exists():
            record = {**record, "rubric_version": _read_json(config).get("rubric_version")}
        development.append(record)
    development.sort(key=lambda record: str(record.get("rubric_version") or ""))
    manifests, events = {}, []
    for label, directory in _run_dirs(run_root).items():
        if (directory / "run_manifest.json").exists():
            manifests[label] = _read_json(directory / "run_manifest.json")
        if (directory / "events.jsonl").exists():
            events.extend(read_jsonl(directory / "events.jsonl"))
    if manifests.get("full", {}).get("status") != "complete":
        blockers.append("As 1.050 avaliações de produção ainda não foram concluídas.")
    summary = None
    if not blockers:
        try:
            calibration, _ = _approved_calibration(args, candidates, prepared, run_root)
            _validate_phase(run_root / "full", candidates, "full")
            items, _, _ = load_blind_dataset(data_dir)
            keys = load_key(data_dir / "private" / "chave" / "chave_modelos.csv", items)
            summary = summarize_results(candidates, keys, events)
            write_json(run_root / "summary.json", summary)
        except (InputError, ValueError) as error:
            blockers.append(str(error))
    execution = {
        "status": "blocked" if blockers else "complete", "phases": manifests,
        "cost_usd": sum(float(value.get("cost_usd", 0)) for value in manifests.values()),
        "known_cost_usd": sum(float(value.get("known_cost_usd", 0)) for value in manifests.values()),
        "estimated_liability_usd": sum(float(value.get("estimated_liability_usd", 0)) for value in manifests.values()),
        "total_calls": sum(int(value.get("attempted_calls", 0)) for value in manifests.values()),
        "valid_results": manifests.get("full", {}).get("valid_results", 0),
        "evaluated_candidates": len({event["blind_id"] for event in events if event.get("phase") == "full" and event.get("status") == "completed"}),
        "usage": {field: sum(int(event.get("usage", {}).get(field, 0)) for event in events if isinstance(event.get("usage"), dict)) for field in ("input_tokens", "output_tokens", "reasoning_tokens")},
    }
    paths = write_reports(
        args.report_dir.resolve(), summary=summary, calibration=calibration,
        execution=execution, context={**_context(args, blockers=blockers), "development": development},
    )
    for path in paths:
        print(path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--env-file", type=Path, default=ROOT.parent / ".env")
    parser.add_argument("--run-name", default="sol-v1")
    subparsers = parser.add_subparsers(dest="command", required=True)
    import_parser = subparsers.add_parser("import-provenance", help="Extrai contratos de run.db originais, em modo somente leitura.")
    import_parser.add_argument("--runs-index", type=Path, required=True)
    import_parser.add_argument("--destination", type=Path)
    replay_parser = subparsers.add_parser("replay-provenance", help="Reconstrói os contratos pelo replay fixado do plano e os confere com a amostra.")
    replay_parser.add_argument("--destination", type=Path)
    prepare_parser = subparsers.add_parser("prepare", help="Importa contratos e prepara entradas cegas.")
    prepare_parser.add_argument("--provenance", type=Path)
    sample_parser = subparsers.add_parser("sample", help="Exporta amostra cega para a anotação de referência.")
    sample_parser.add_argument("--annotator", default=DEFAULT_ANNOTATOR)
    for name in ("pilot", "run"):
        command = subparsers.add_parser(name)
        command.add_argument("--budget-usd", type=float, required=True, help="Teto em USD: pilot cobre desenvolvimento e validação; run inclui a calibração.")
        command.add_argument("--concurrency", type=int, default=4)
        command.add_argument("--reference", type=Path)
        if name == "pilot":
            command.add_argument("--split", choices=("development", "validation"), default="validation")
    report_parser = subparsers.add_parser("report", help="Gera ambos os Markdown; sem resultados, emite diagnóstico.")
    report_parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    report_parser.add_argument("--reference", type=Path)
    report_parser.add_argument("--tests-summary", default="")
    args = parser.parse_args(argv)
    if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in {".", ".."}:
        parser.error("--run-name deve ser um nome simples de diretório.")
    if args.command in {"pilot", "run"} and (not 0 < args.budget_usd < float("inf") or args.concurrency < 1):
        parser.error("Orçamento e concorrência devem ser positivos e finitos.")
    commands = {
        "import-provenance": import_provenance, "replay-provenance": replay_provenance, "prepare": prepare,
        "sample": sample, "pilot": pilot, "run": run, "report": report,
    }
    try:
        return commands[args.command](args)
    except InputError as error:
        print(str(error), file=sys.stderr)
        return 2
    except Exception as error:
        # Exception bodies from network clients must not expose credentials.
        print(f"Falha na etapa {args.command} ({type(error).__name__}).", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
