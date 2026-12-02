"""Command line for annotation, pilot evaluation, labeling and publication."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from dataset_task_labeler.config import CONFIG_FILE, LabelerConfig, compare_identity, load_config, save_config
from dataset_task_labeler.paths import resolve_path
from dataset_task_labeler.profiles import PROFILES, resolve_profile
from dataset_task_labeler.taxonomy import TASK_NAMES, TAXONOMY_VERSION


app = typer.Typer(
    name="dataset-task-labeler",
    help="Rotula cada linha de um dataset com as tarefas de SFT aplicáveis (coluna sft_applicable_tasks).",
    no_args_is_help=True,
)
console = Console()

WorkDir = Annotated[Path, typer.Option("--work-dir", help="Diretório da execução (estado, logs, exportação).")]
Profile = Annotated[str | None, typer.Option("--profile", help=f"Perfil embutido: {', '.join(sorted(PROFILES))}.")]


def _config(work_dir: Path, profile: str | None, *, reconfigure: bool = False) -> LabelerConfig:
    path = work_dir / CONFIG_FILE
    if path.exists():
        stored = load_config(work_dir)
        if profile is not None:
            requested = resolve_profile(profile)
            problems = [problem for problem in compare_identity(stored, requested) if "model" not in problem]
            if problems and not reconfigure:
                raise typer.BadParameter(
                    f"{path} foi criado com outra configuração: " + "; ".join(problems) + ". Use outro --work-dir."
                )
        return stored
    if profile is None:
        raise typer.BadParameter(f"{path} não existe; informe --profile na primeira execução")
    config = resolve_profile(profile)
    save_config(config, work_dir)
    return config


def _ui(work_dir: Path):  # noqa: ANN202 - Rich UI context manager
    from dataset_task_labeler.progress import RichRunUI

    return RichRunUI(console, log_path=work_dir / "logs" / "run.log")


@app.command("auto-annotate")
def auto_annotate(
    work_dir: WorkDir,
    model: Annotated[str, typer.Option(help="Modelo OpenAI para a referência independente.")] = "gpt-6.2-astra",
    reasoning_effort: Annotated[str, typer.Option("--reasoning-effort", help="Esforço de raciocínio do anotador.")] = "high",
    budget_usd: Annotated[float, typer.Option("--budget-usd", min=0.01, help="Teto acumulado em USD, inclusive nas retomadas.")] = 100.0,
    max_docs: Annotated[int | None, typer.Option("--max-docs", min=1, help="Anotar apenas os primeiros N documentos para medir custo.")] = None,
    concurrency: Annotated[int, typer.Option(min=1, help="Máximo de chamadas simultâneas.")] = 4,
    max_output_tokens: Annotated[int, typer.Option("--max-output-tokens", min=1, help="Limite de tokens de saída, incluindo raciocínio.")] = 8192,
    max_attempts: Annotated[int, typer.Option("--max-attempts", min=1, help="Limite de tentativas por documento, acumulado nas retomadas.")] = 3,
) -> None:
    """Anota a amostra pela API, com evidências, orçamento e checkpoints."""

    from dataset_task_labeler.auto_annotation import AnnotationSettings, run_auto_annotation
    from dataset_task_labeler.engine import SignalGuard, StopFlag

    try:
        settings = AnnotationSettings(
            model=model,
            reasoning_effort=reasoning_effort,
            budget_usd=budget_usd,
            concurrency=concurrency,
            max_output_tokens=max_output_tokens,
            max_attempts=max_attempts,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    stop = StopFlag()
    with SignalGuard(stop), _ui(work_dir) as ui:
        manifest = run_auto_annotation(work_dir, settings, max_docs=max_docs, log=ui.log, stop=stop)
    console.print(
        f"Referência automática: {manifest['completed_documents']}/{manifest['total_documents']} documentos · "
        f"custo estimado US$ {manifest['cost_usd']:.4f} / {manifest['budget_usd']:.2f} · "
        f"estado {manifest['status']}"
    )
    console.print(f"Artefatos: {work_dir / 'pilot' / 'auto_annotation'}")
    if manifest["status"] == "interrupted":
        raise typer.Exit(130)
    if manifest["status"] in {"budget_exhausted", "failed", "completed_with_errors"}:
        raise typer.Exit(3)


@app.command()
def pilot(
    work_dir: WorkDir,
    profile: Profile = None,
    gold: Annotated[Path | None, typer.Option("--gold", help="CSV adjudicado (sample_id + 25 colunas 0/1).")] = None,
    auto_reference: Annotated[Path | None, typer.Option("--auto-reference", help="JSONL de referência automática independente, com seu manifest.")] = None,
    phase: Annotated[list[str] | None, typer.Option("--phase", help="Executar só estas fases.")] = None,
    redo: Annotated[list[str] | None, typer.Option("--redo", help="Refazer estas fases mesmo se concluídas.")] = None,
    skip_sweep: Annotated[bool, typer.Option("--skip-sweep", help="Usar os parâmetros padrão sem varredura.")] = False,
) -> None:
    """Prepara o piloto ou avalia contra uma referência humana ou automática."""

    from dataset_task_labeler.engine import StopFlag
    from dataset_task_labeler.pilot import PHASES, apply_decision, evaluate_gold, run_pilot

    if gold is not None and auto_reference is not None:
        raise typer.BadParameter("--gold e --auto-reference são mutuamente exclusivos")
    config = _config(work_dir, profile)
    if gold is not None or auto_reference is not None:
        if auto_reference is not None:
            from dataset_task_labeler.auto_evaluation import evaluate_auto_reference

            decision = evaluate_auto_reference(work_dir, config, auto_reference)
        else:
            decision = evaluate_gold(work_dir, config, gold)
        automatic = auto_reference is not None
        table = Table(title="Concordância com a referência automática (teste)" if automatic else "Avaliação na amostra humana (teste)")
        columns = ["configuração", "P mínima", "R mínima", "cobertura"] if automatic else ["configuração", "P macro", "R macro"]
        for column in [*columns, "dias", "passa", *([] if automatic else ["alertas"])]:
            table.add_column(column)
        for name, evaluation in decision["evaluations"].items():
            test = evaluation["test"]
            estimate = evaluation.get("estimate") or {}
            if automatic:
                values = [
                    name,
                    f"{(test.get('conservative_macro_precision') or 0):.3f}",
                    f"{(test.get('conservative_macro_recall') or 0):.3f}",
                    f"{test.get('coverage', 0):.1%}",
                ]
            else:
                values = [name, f"{(test['macro_precision'] or 0):.3f}", f"{(test['macro_recall'] or 0):.3f}"]
            table.add_row(
                *values,
                f"{estimate['total_days']:.2f}" if estimate.get("total_days") else "—",
                "sim" if evaluation["passes"] else "não",
                *([] if automatic else ["; ".join(evaluation["warnings"])[:80]]),
            )
        console.print(table)
        if automatic:
            console.print(f"Métricas completas e alertas: {work_dir / 'pilot' / 'automatic_decision.json'}")
        if decision["passed"]:
            apply_decision(work_dir, config, decision)
            console.print(f"[green]Escolhida:[/] {decision['chosen']} (gravada em {work_dir / CONFIG_FILE})")
            if decision["warnings"]:
                console.print("[yellow]Confira antes da onda de 100 mil linhas:[/] " + "; ".join(decision["warnings"]))
        else:
            console.print("[red]Nenhuma configuração atingiu as metas; ajuste as instruções na calibração antes de uma nova avaliação.[/]")
            raise typer.Exit(2)
        return
    phases = tuple(phase) if phase else PHASES
    if skip_sweep:
        phases = tuple(name for name in phases if name != "sweep")
    stop = StopFlag()
    with _ui(work_dir) as ui:
        loaded = run_pilot(work_dir, config, ui=ui, stop=stop, phases=phases, redo=tuple(redo or ()))
    if stop.requested:
        console.print("[yellow]Piloto interrompido; execute o mesmo comando para continuar.[/]")
        raise typer.Exit(130)
    if "report" in loaded:
        console.print(f"Relatório: {work_dir / 'pilot' / 'report.md'}")
        console.print(f"Pacote de anotação: {work_dir / 'pilot' / 'annotation'}")


@app.command()
def adjudicate(
    work_dir: WorkDir,
    first: Annotated[Path, typer.Argument(help="CSV do anotador A.")],
    second: Annotated[Path, typer.Argument(help="CSV do anotador B.")],
    resolved: Annotated[Path | None, typer.Option("--resolved", help="adjudication.csv com a coluna final preenchida.")] = None,
) -> None:
    """Mede a concordância entre anotadores e monta o arquivo gold."""

    from dataset_task_labeler.pilot import adjudicate as run_adjudication

    result = run_adjudication(work_dir, first, second, resolved=resolved)
    table = Table(title=f"Concordância ({result['samples']} documentos, {result['disagreements']} divergências)")
    for column in ("tarefa", "concordância", "kappa", "divergências"):
        table.add_column(column)
    for name, values in result["agreement"].items():
        kappa = values["kappa"]
        table.add_row(name, f"{values['agreement']:.3f}", f"{kappa:.3f}" if kappa is not None else "—", str(values["disagreements"]))
    console.print(table)
    console.print(f"Arquivo: {result.get('gold') or result.get('adjudication')}")


SELECT_PHASES = ("catalog", "upstream", "families", "embed", "topics", "pool", "dataset")


@app.command()
def select(
    work_dir: WorkDir,
    phase: Annotated[list[str] | None, typer.Option("--phase", help=f"Executar só estas fases ({', '.join(SELECT_PHASES)}).")] = None,
    redo: Annotated[bool, typer.Option("--redo", help="Refazer as fases pedidas mesmo se concluídas.")] = False,
    workers: Annotated[int, typer.Option(min=1, help="Processos para leitura e hash.")] = 16,
    upstream_revision: Annotated[str | None, typer.Option("--upstream-revision", help="Revisão do dataset de reescritas de origem (padrão: a atual).")] = None,
    upstream_dir: Annotated[Path | None, typer.Option("--upstream-dir", help="Cópia local do dataset de origem (<estilo>/*.parquet); dispensa o Hub.")] = None,
    token_env: Annotated[str, typer.Option("--token-env", help="Variável com o token de leitura do Hub.")] = "HF_TOKEN",
    gpus: Annotated[list[int] | None, typer.Option("--gpu", help="GPUs para os embeddings (padrão: 0 a 3).")] = None,
    embed_backend: Annotated[str, typer.Option("--embed-backend", help="vllm, ou hash para testes sem GPU.")] = "vllm",
    clusters: Annotated[int, typer.Option(min=1, help="Número de temas do k-means.")] = 4096,
    threshold: Annotated[float, typer.Option("--threshold", help="Similaridade de cosseno que une duas famílias quase duplicadas.")] = 0.92,
    device: Annotated[str | None, typer.Option("--device", help="Dispositivo do k-means (padrão: cuda se houver).")] = None,
    pool_size: Annotated[int, typer.Option("--pool-size", min=1, help="Documentos do pool ordenado.")] = 300_000,
    alpha: Annotated[float, typer.Option(min=0.0, max=1.0, help="Expoente das cotas por tema (1 = proporcional, 0 = igual).")] = 0.5,
    min_chars: Annotated[int, typer.Option("--min-chars", min=0, help="Tamanho mínimo do documento.")] = 400,
    max_chars: Annotated[int, typer.Option("--max-chars", min=1, help="Tamanho máximo do documento.")] = 40_000,
    train_size: Annotated[int, typer.Option("--train-size", min=1, help="Documentos do split train do dataset do pool (os que serão rotulados).")] = 300_000,
    reserve_size: Annotated[int, typer.Option("--reserve-size", min=0, help="Documentos do split reserve, logo depois do train na ordem do pool.")] = 300_000,
    title: Annotated[str, typer.Option("--title", help="Título do card do dataset do pool.")] = "CutIA — pool de documentos base para SFT (v1)",
) -> None:
    """Seleciona o pool de documentos base: catálogo, origem das reescritas, famílias, embeddings, temas e pool."""

    from dataset_task_labeler.publish import read_token
    from dataset_task_labeler.selection import SELECTION_DIR
    from dataset_task_labeler.selection.catalog import build_catalog, catalog_path
    from dataset_task_labeler.selection.embed import EMBED_SUMMARY, EmbedSettings, embed_dir, embed_representatives
    from dataset_task_labeler.selection.grouping import build_families, families_path
    from dataset_task_labeler.selection.materialize import MANIFEST_FILE, build_pool_dataset, dataset_dir, render_pool_card
    from dataset_task_labeler.selection.pool import PoolSettings, build_pool, pool_path
    from dataset_task_labeler.selection.topics import TopicSettings, topics_path
    from dataset_task_labeler.selection.upstream import UPSTREAM_REPO, UpstreamSource, link_upstream, links_path

    phases = tuple(phase) if phase else SELECT_PHASES
    unknown = set(phases) - set(SELECT_PHASES)
    if unknown:
        raise typer.BadParameter(f"fases desconhecidas: {sorted(unknown)}")
    config = _config(work_dir, None)
    outputs = {
        "catalog": catalog_path(work_dir), "upstream": links_path(work_dir), "families": families_path(work_dir),
        "embed": embed_dir(work_dir) / EMBED_SUMMARY, "topics": topics_path(work_dir), "pool": pool_path(work_dir),
        "dataset": dataset_dir(work_dir) / MANIFEST_FILE,
    }
    with _ui(work_dir) as ui:
        for name in SELECT_PHASES:
            if name not in phases:
                continue
            if outputs[name].exists() and not redo:
                ui.log(f"seleção: fase {name} já concluída ({outputs[name]})")
                continue
            ui.log(f"seleção: fase {name}")
            if name == "catalog":
                summary = build_catalog(work_dir, config, workers=workers, log=ui.log)
                for source, values in summary["sources"].items():
                    ui.log(f"  {source}: {values['inputs']:,} entradas".replace(",", "."))
            elif name == "upstream":
                if redo:
                    shutil.rmtree(work_dir / SELECTION_DIR / "upstream", ignore_errors=True)
                source = UpstreamSource(
                    repo=UPSTREAM_REPO,
                    revision=upstream_revision,
                    local_dir=upstream_dir,
                    token=None if upstream_dir is not None else read_token(token_env),
                )
                summary = link_upstream(work_dir, source=source, workers=min(workers, 4), log=ui.log)
                ui.log(
                    f"  {summary['linked']:,} de {summary['rewrites']:,} reescritas ligadas a {summary['articles']:,} artigos "
                    f"({summary['linked_fraction']:.2%})".replace(",", ".")
                )
            elif name == "families":
                summary = build_families(work_dir, log=ui.log)
                for size, values in summary["random_sample_repeats"].items():
                    ui.log(f"  amostra aleatória de {int(size):,}: {values['fraction']:.1%} repetiriam um artigo já sorteado".replace(",", "."))
            elif name == "embed":
                if redo:
                    shutil.rmtree(embed_dir(work_dir), ignore_errors=True)
                settings = EmbedSettings(backend=embed_backend, gpus=tuple(gpus) if gpus else (0, 1, 2, 3))
                summary = embed_representatives(work_dir, config, settings=settings, log=ui.log)
                ui.log(f"  {summary['representatives']:,} vetores de dimensão {summary['dimension']}".replace(",", "."))
            elif name == "topics":
                from dataset_task_labeler.selection.topics import run_topics

                summary = run_topics(work_dir, settings=TopicSettings(clusters=clusters, threshold=threshold, device=device), log=ui.log)
                used = (summary.get("calibration") or {}).get("at_threshold") or {}
                ui.log(
                    f"  limiar {summary['threshold']:.3f}: une {used.get('distinct_neighbours_merged', 0):.2%} dos vizinhos de artigos distintos "
                    f"(e {used.get('known_duplicates_merged', 0):.1%} das reescritas do mesmo artigo, já ligadas pela origem)"
                )
                ui.log(f"  {summary['units']:,} unidades de {summary['representatives']:,} famílias".replace(",", "."))
            elif name == "dataset":
                splits = [("train", 0, train_size)] + ([("reserve", train_size, train_size + reserve_size)] if reserve_size else [])
                manifest = build_pool_dataset(work_dir, config, splits=splits, log=ui.log)
                upcoming = (
                    f"A split `train` será rotulada com `{config.primary.model}` nas {len(TASK_NAMES)} tarefas da taxonomia "
                    f"`{TAXONOMY_VERSION}`; a coluna `{config.output_column}` entra numa revisão deste repositório marcada com tag."
                )
                (dataset_dir(work_dir) / "README.md").write_text(render_pool_card(work_dir, manifest, title=title, upcoming=upcoming), encoding="utf-8")
                ui.log(f"  dataset do pool em {dataset_dir(work_dir)}")
            else:
                settings = PoolSettings(size=pool_size, alpha=alpha, min_chars=min_chars, max_chars=max_chars)
                summary = build_pool(work_dir, settings=settings, log=ui.log)
                chosen, baseline = summary["pool"], summary["random_sample_same_size"]
                ui.log(
                    f"  pool: {chosen['documents']:,} documentos, {chosen['repeated_units']:,} repetições de unidade, "
                    f"{chosen['topics_covered']:,} temas (entropia {chosen['topic_entropy_bits']:.2f} bits)".replace(",", ".")
                )
                ui.log(
                    f"  amostra aleatória: {baseline['repeated_units']:,} repetições, {baseline['topics_covered']:,} temas "
                    f"(entropia {baseline['topic_entropy_bits']:.2f} bits)".replace(",", ".")
                )
    console.print(f"Artefatos: {work_dir / SELECTION_DIR}")


@app.command("publish-pool")
def publish_pool(
    work_dir: WorkDir,
    repo_id: Annotated[str, typer.Option("--repo-id", help="Repositório de dataset de destino, por exemplo br-llm-data/cutia-sft-base-pool-v1.")],
    gated: Annotated[str, typer.Option("--gated", help="Modo de acesso: manual ou auto.")] = "manual",
    token_env: Annotated[str, typer.Option("--token-env", help="Variável com o token de escrita da organização.")] = "HF_ORG_TOKEN",
    yes: Annotated[bool, typer.Option("--yes", help="Publica sem pedir confirmação.")] = False,
) -> None:
    """Publica o dataset do pool (selection/dataset) no Hub: privado, conferido, gated e só então visível."""

    from dataset_task_labeler.publish import read_token
    from dataset_task_labeler.selection.materialize import MANIFEST_FILE, dataset_dir
    from dataset_task_labeler.selection.publish_pool import PoolPublishError, publish_pool_dataset, stream_splits

    if gated not in {"manual", "auto"}:
        raise typer.BadParameter("--gated deve ser manual ou auto")
    folder = dataset_dir(work_dir)
    if not (folder / MANIFEST_FILE).exists():
        raise typer.BadParameter(f"{folder} não tem {MANIFEST_FILE}; rode `select --phase dataset` antes")
    manifest = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
    token = read_token(token_env)
    if not token:
        raise typer.BadParameter(f"{token_env} não está no ambiente nem no .env")
    summary = ", ".join(f"{name} {split['rows']:,}".replace(",", ".") for name, split in manifest["splits"].items())
    console.print(f"Publicar {len(manifest['files'])} arquivos ({summary}) em [bold]{repo_id}[/], gated={gated}.")
    if not yes and not typer.confirm("Confirmar a publicação?"):
        raise typer.Exit(1)
    from huggingface_hub import HfApi

    try:
        result = publish_pool_dataset(
            folder, repo_id, api=HfApi(token=token), gated=gated,
            stream_check=lambda repo: stream_splits(repo, list(manifest["splits"]), token), log=console.print,
        )
    except PoolPublishError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(3) from None
    console.print(f"[green]Publicado:[/] https://huggingface.co/datasets/{repo_id} (commit {result['sha']}, gated={result['gated']}, linhas lidas {result['streamed']})")


@app.command()
def run(
    work_dir: WorkDir,
    profile: Profile = None,
    max_rows: Annotated[int | None, typer.Option("--max-rows", help="Limita a execução às primeiras N linhas de train.")] = None,
    retry_errors: Annotated[bool, typer.Option("--retry-errors", help="Tenta de novo entradas com erro técnico.")] = False,
    skip_quality_gate: Annotated[bool, typer.Option("--skip-quality-gate", help="Executa sem a aprovação do piloto.")] = False,
    stage: Annotated[list[str] | None, typer.Option("--stage", help="primary e/ou review (padrão: ambas).")] = None,
    pool: Annotated[Path | None, typer.Option("--pool", help="pool.parquet de `select`: rotula só esses documentos (o alcance fica gravado).")] = None,
    pool_size: Annotated[int | None, typer.Option("--pool-size", min=1, help="Primeiros N documentos do pool (padrão: todos).")] = None,
) -> None:
    """Rotula (ou retoma) as linhas de train, ou só o pool de seleção; pode ser interrompido e retomado."""

    from dataset_task_labeler.engine import StopFlag, run_labeling
    from dataset_task_labeler.pilot import quality_gate

    config = _config(work_dir, profile)
    passed, reason = quality_gate(work_dir, config)
    if not passed and not skip_quality_gate:
        console.print(f"[red]{reason}.[/] Avalie com `pilot --gold` ou `pilot --auto-reference`, ou use --skip-quality-gate conscientemente.")
        raise typer.Exit(2)
    if pool_size is not None and pool is None:
        raise typer.BadParameter("--pool-size requer --pool")
    stages = tuple(stage) if stage else ("primary", "review")
    unknown = set(stages) - {"primary", "review"}
    if unknown:
        raise typer.BadParameter(f"etapas desconhecidas: {sorted(unknown)}")
    stop = StopFlag()
    with _ui(work_dir) as ui:
        ui.log(reason if passed else "executando sem a aprovação do piloto (--skip-quality-gate)")
        try:
            outcome = run_labeling(
                work_dir, config, max_rows=max_rows, retry_errors=retry_errors, ui=ui, stop=stop, stages=stages,
                pool_path=pool, pool_size=pool_size,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from None
    counts = outcome.counts
    console.print(
        f"Estado: [bold]{outcome.status}[/] · finalizadas {counts['finalized_rows']:,}/{counts['target_rows']:,} · "
        f"revisão pendente {counts['review_rows']:,} · falhas {counts['error_rows']:,}".replace(",", ".")
    )
    if outcome.status == "interrupted":
        console.print("Retome com o mesmo comando no mesmo diretório.")
        raise typer.Exit(130)
    if outcome.status == "completed_with_errors":
        console.print("Há erros técnicos; resolva com `run --retry-errors` antes de publicar.")
        raise typer.Exit(3)


@app.command()
def status(
    work_dir: WorkDir,
    watch: Annotated[bool, typer.Option("--watch", help="Atualiza continuamente (Ctrl-C para sair).")] = False,
    interval: Annotated[float, typer.Option("--interval")] = 2.0,
) -> None:
    """Mostra o progresso gravado pela execução (pode rodar em outra sessão SSH)."""

    from dataset_task_labeler.progress import show_status

    show_status(work_dir, watch=watch, interval=interval, console=console)


@app.command()
def export(
    work_dir: WorkDir,
    workers: Annotated[int, typer.Option("--workers")] = 6,
) -> None:
    """Consolida e verifica os Parquets rotulados em <work-dir>/export."""

    from dataset_task_labeler.export import ExportError, export_dataset

    config = load_config(work_dir)
    try:
        manifest = export_dataset(work_dir, config, workers=workers, log=console.print)
    except ExportError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(3) from exc
    console.print(json.dumps(manifest["coverage"], ensure_ascii=False, indent=2))


@app.command()
def publish(
    work_dir: WorkDir,
    tag: Annotated[str | None, typer.Option("--tag")] = None,
    branch: Annotated[str | None, typer.Option("--branch", help="Branch de preparação.")] = None,
    token_env: Annotated[str | None, typer.Option("--token-env", help="Variável com o token do Hub.")] = None,
    skip_export: Annotated[bool, typer.Option("--skip-export", help="Usa a exportação existente.")] = False,
    yes: Annotated[bool, typer.Option("--yes", help="Não pedir confirmação.")] = False,
    workers: Annotated[int, typer.Option("--workers")] = 6,
) -> None:
    """Consolida, verifica, envia para a branch de preparação, valida pelo SHA e cria a tag."""

    from dataset_task_labeler.export import ExportError, export_dataset
    from dataset_task_labeler.publish import PublishError, publish as run_publish, read_token

    config = load_config(work_dir)
    variable = token_env or config.publish.token_env
    token = read_token(variable)
    if not token:
        console.print(f"[red]Token do Hub não encontrado em {variable} (ambiente ou .env).[/]")
        raise typer.Exit(2)
    tag = tag or config.publish.tag
    branch = branch or config.publish.staging_branch
    if not yes:
        if not sys.stdin.isatty():
            console.print("[red]Confirmação necessária: rode em um terminal ou use --yes.[/]")
            raise typer.Exit(2)
        typer.confirm(
            f"Publicar em {config.dataset.repo_id}: branch {branch} a partir de {config.dataset.revision[:12]} e tag {tag}?",
            abort=True,
        )
    try:
        if not skip_export:
            export_dataset(work_dir, config, workers=workers, log=console.print)
        report = run_publish(work_dir, config, token=token, tag=tag, staging_branch=branch, log=console.print)
    except (ExportError, PublishError) as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(3) from exc
    console.print(f"[green]Publicado:[/] {report['url']} (commit {report['sha']})")


@app.command("publish-split")
def publish_split_command(
    work_dir: WorkDir,
    split: Annotated[str, typer.Option("--split", help="Único split completo a atualizar no Hub.")],
    branch: Annotated[str | None, typer.Option("--branch", help="Branch de destino; padrão: publish.staging_branch.")] = None,
    repo_ids: Annotated[list[str] | None, typer.Option("--repo-id", help="Repositório de destino; repita para publicar em mais de um.")] = None,
    token_env: Annotated[str | None, typer.Option("--token-env", help="Variável com o token de escrita do Hub.")] = None,
    skip_export: Annotated[bool, typer.Option("--skip-export", help="Verifica e usa a exportação existente.")] = False,
    workers: Annotated[int, typer.Option("--workers", min=1)] = 6,
) -> None:
    """Atualiza apenas um split em um commit, preservando os demais arquivos remotos."""

    from dataset_task_labeler.export import ExportError, export_dataset
    from dataset_task_labeler.publish import PublishError, read_token
    from dataset_task_labeler.split_publish import publish_split
    from dataset_task_labeler.state import RunLock

    config = load_config(work_dir)
    token = read_token(token_env or config.publish.token_env)
    if not token:
        console.print(f"[red]Token de escrita não encontrado em {token_env or config.publish.token_env}.[/]")
        raise typer.Exit(2)
    if tuple(config.dataset.label_splits) != (split,):
        raise typer.BadParameter("--split deve ser o único split configurado em dataset.label_splits")
    try:
        with RunLock(work_dir):
            if not skip_export:
                export_dataset(work_dir, config, workers=workers, log=console.print)
            reports = [
                publish_split(work_dir, config, split=split, token=token, branch=branch, repo_id=repo, log=console.print)
                for repo in dict.fromkeys(repo_ids or [config.dataset.repo_id])
            ]
    except (ExportError, PublishError, RuntimeError) as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(3) from exc
    for report in reports:
        console.print(f"[green]Split {split} publicado:[/] {report['url']} (commit {report['sha']})")


@app.command("watch-publish")
def watch_publish_command(
    work_dir: WorkDir,
    split: Annotated[str, typer.Option("--split", help="Split completo a publicar ao terminar a rotulagem.")],
    branch: Annotated[str | None, typer.Option("--branch", help="Branch de destino; padrão: publish.staging_branch.")] = None,
    repo_ids: Annotated[list[str] | None, typer.Option("--repo-id", help="Repositório de destino; repita para aguardar a publicação em todos.")] = None,
    interval: Annotated[float, typer.Option("--interval", min=1)] = 60.0,
    workers: Annotated[int, typer.Option("--workers", min=1)] = 6,
    once: Annotated[bool, typer.Option("--once", help="Verifica uma vez; publica somente se a execução já estiver completa.")] = False,
) -> None:
    """Aguarda o split inteiro, exporta e publica em um commit sem alterar os demais splits."""

    from dataset_task_labeler.auto_publish import AutoPublishError, watch_and_publish
    from dataset_task_labeler.export import ExportError
    from dataset_task_labeler.publish import PublishError

    try:
        report = watch_and_publish(
            work_dir, split=split, branch=branch, repo_ids=tuple(repo_ids) if repo_ids else None,
            interval=interval, workers=workers, once=once, log=console.print,
        )
    except (AutoPublishError, ExportError, PublishError, RuntimeError) as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(3) from exc
    if report is not None:
        for publication in report.get("publications", [report]):
            console.print(f"[green]Split {split} publicado:[/] {publication['url']} (commit {publication['sha']})")


@app.command()
def doctor(work_dir: WorkDir, profile: Profile = None) -> None:
    """Confere GPUs, vLLM, modelos em cache, espaço em disco e tmux."""

    config = _config(work_dir, profile) if (profile or (work_dir / CONFIG_FILE).exists()) else None
    table = Table(title="Ambiente")
    table.add_column("item")
    table.add_column("valor")
    try:
        gpus = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout.strip().replace("\n", " | ")
    except (OSError, subprocess.SubprocessError) as exc:
        gpus = f"indisponível ({exc})"
    table.add_row("GPUs", gpus)
    try:
        import vllm

        table.add_row("vLLM", vllm.__version__)
    except ImportError:
        table.add_row("vLLM", "não instalado (pip install -e 'tools/dataset_task_labeler[gpu]')")
    usage = shutil.disk_usage(work_dir if work_dir.exists() else Path.cwd())
    table.add_row("Disco livre", f"{usage.free / 1e9:.0f} GB")
    table.add_row("tmux", shutil.which("tmux") or "não encontrado")
    if config is not None:
        from huggingface_hub import snapshot_download

        cache = str(resolve_path(Path(config.model_cache_dir).expanduser()).resolve())
        engines = {engine.model: engine for engine in [config.primary, config.review, *config.candidate_models.values()]}
        for model, engine in engines.items():
            if engine.backend != "vllm":
                continue
            try:
                snapshot_download(model, revision=engine.revision, cache_dir=cache, local_files_only=True)
                found = "em cache"
            except Exception:  # noqa: BLE001
                found = "ausente (será baixado)"
            table.add_row(model, f"{(engine.revision or 'main')[:12]} · {found}")
    console.print(table)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
