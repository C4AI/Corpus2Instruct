"""Terminal progress: a Rich bar for ``run`` and a live panel for ``status --watch``."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, ProgressColumn, SpinnerColumn, TaskID, TextColumn
from rich.table import Table
from rich.text import Text

from dataset_task_labeler.state import RunState


def fmt_int(value: int | float | None) -> str:
    if value is None:
        return "—"
    return f"{int(value):,}".replace(",", ".")


def fmt_rate(value: float | None) -> str:
    if not value:
        return "0,0"
    return f"{value:,.1f}".replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds != seconds or seconds < 0:
        return "—"
    seconds = int(seconds)
    days, rest = divmod(seconds, 86_400)
    hours, rest = divmod(rest, 3_600)
    minutes, secs = divmod(rest, 60)
    if days:
        return f"{days}d {hours:02d}h{minutes:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class _Counts(ProgressColumn):
    def render(self, task: Any) -> Text:
        return Text(f"{fmt_int(task.completed)}/{fmt_int(task.total)}")


class _Fields(ProgressColumn):
    def render(self, task: Any) -> Text:
        fields = task.fields
        return Text.from_markup(
            f"finalizadas {fmt_int(fields.get('finalized'))}/{fmt_int(fields.get('target'))} · "
            f"{fmt_rate(fields.get('rate'))} docs/s · ETA {fmt_duration(fields.get('eta'))} · "
            f"revisão {fmt_int(fields.get('review'))} · "
            f"falhas [{'red' if fields.get('errors') else 'green'}]{fmt_int(fields.get('errors'))}[/]"
        )


class RichRunUI:
    """Progress bar for a running ``run``; messages scroll above it."""

    def __init__(self, console: Console | None = None, log_path: Path | None = None) -> None:
        self.console = console or Console()
        self.log_path = log_path
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.fields[stage]}"),
            BarColumn(bar_width=None),
            _Counts(),
            _Fields(),
            console=self.console,
            transient=False,
            refresh_per_second=2,
        )
        self.task: TaskID | None = None
        self.stage: str | None = None
        self.last_line = 0.0

    def __enter__(self) -> RichRunUI:
        if self.console.is_terminal:
            self.progress.start()
        return self

    def __exit__(self, *_args: object) -> None:
        if self.console.is_terminal:
            self.progress.stop()

    def log(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        if self.console.is_terminal:
            self.progress.console.print(line, highlight=False)
        else:
            print(line, flush=True)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{time.strftime('%F %T')} {message}\n")

    def update(self, snapshot: dict[str, Any]) -> None:
        stage = snapshot.get("stage_label") or snapshot.get("stage")
        fields = {
            "stage": stage,
            "finalized": snapshot.get("finalized_rows"),
            "target": snapshot.get("target_rows"),
            "rate": snapshot.get("docs_per_second"),
            "eta": snapshot.get("eta_seconds"),
            "review": snapshot.get("review_rows"),
            "errors": snapshot.get("error_rows"),
        }
        total = snapshot.get("stage_total")
        done = snapshot.get("stage_done")
        if total is None:
            total = snapshot.get("target_rows") or 0
            done = snapshot.get("finalized_rows") or 0
        if self.task is None or stage != self.stage:
            if self.task is not None:
                previous = next(task for task in self.progress.tasks if task.id == self.task)
                self.progress.update(self.task, completed=previous.total)
            self.task = self.progress.add_task(str(stage), total=max(total, 1), **fields)
            self.stage = stage
        self.progress.update(self.task, total=max(total, 1), completed=done, **fields)
        if not self.console.is_terminal and time.monotonic() - self.last_line >= 30:
            self.last_line = time.monotonic()
            print(render_line(snapshot), flush=True)


def render_line(snapshot: dict[str, Any]) -> str:
    return (
        f"[{snapshot.get('stage_label') or snapshot.get('stage')}] "
        f"{fmt_int(snapshot.get('stage_done'))}/{fmt_int(snapshot.get('stage_total'))} · "
        f"finalizadas {fmt_int(snapshot.get('finalized_rows'))}/{fmt_int(snapshot.get('target_rows'))} · "
        f"{fmt_rate(snapshot.get('docs_per_second'))} docs/s · ETA {fmt_duration(snapshot.get('eta_seconds'))} · "
        f"revisão {fmt_int(snapshot.get('review_rows'))} · falhas {fmt_int(snapshot.get('error_rows'))}"
    )


def _bar(done: int, total: int, width: int = 40) -> str:
    if total <= 0:
        return "─" * width
    filled = min(width, int(width * done / total))
    return "━" * filled + "╺" + "─" * max(width - filled - 1, 0)


def status_renderable(work_dir: Path) -> Group:
    with RunState.open(work_dir, read_only=True) as state:
        snapshot = state.read_progress()
        summary = state.get_meta("scan_summary", {}) or {}
    if snapshot is None:
        return Group(Text("nenhuma execução registrada ainda"))
    age = time.time() - float(snapshot.get("updated_at", 0))
    running = snapshot.get("status") in {"running", "stopping"} and age < 60
    state_label = "em execução" if running else ("parada (sem atualização há %s)" % fmt_duration(age) if snapshot.get("status") in {"running", "stopping"} else snapshot.get("status"))
    header = Table.grid(padding=(0, 2))
    header.add_column(style="bold")
    header.add_column()
    header.add_row("Diretório", str(work_dir))
    header.add_row("Estado", str(state_label))
    if snapshot.get("stop_reason"):
        header.add_row("Motivo da parada", str(snapshot["stop_reason"]))
    header.add_row("Etapa", f"{snapshot.get('stage_label') or snapshot.get('stage')} · {snapshot.get('engine', '')}")
    total = int(snapshot.get("stage_total") or 0)
    done = int(snapshot.get("stage_done") or 0)
    if total:
        header.add_row("Progresso da etapa", f"{_bar(done, total)} {fmt_int(done)}/{fmt_int(total)} ({100 * done / total:.1f}%)")
    header.add_row(
        "Linhas finalizadas",
        f"{fmt_int(snapshot.get('finalized_rows'))}/{fmt_int(snapshot.get('target_rows'))}"
        + (f" (train: {fmt_int(summary.get('rows'))})" if summary else ""),
    )
    header.add_row("Docs/s", fmt_rate(snapshot.get("docs_per_second")))
    header.add_row("ETA da etapa", fmt_duration(snapshot.get("eta_seconds")))
    header.add_row("Em revisão", f"{fmt_int(snapshot.get('review_rows'))} (longos: {fmt_int(snapshot.get('long_rows'))})")
    header.add_row("Falhas", fmt_int(snapshot.get("error_rows")))
    parts: list[Any] = [header]
    workers = snapshot.get("workers") or []
    if workers:
        table = Table(title="Réplicas", expand=True)
        for column in ("réplica", "GPUs", "estado", "docs", "docs/s", "reinícios", "KV", "cache prefixo"):
            table.add_column(column)
        for worker in workers:
            metrics = worker.get("metrics") or {}
            queries = metrics.get("prefix_cache_queries") or 0
            hits = metrics.get("prefix_cache_hits") or 0
            kv = metrics.get("kv_cache_usage")
            table.add_row(
                str(worker.get("worker")),
                ",".join(str(gpu) for gpu in worker.get("gpus", [])),
                "desativada" if worker.get("retired") else ("pronta" if worker.get("ready") else ("carregando" if worker.get("alive") else "parada")),
                fmt_int(worker.get("done")),
                fmt_rate(worker.get("docs_per_second")),
                str(worker.get("restarts", 0)),
                f"{100 * kv:.0f}%" if isinstance(kv, (int, float)) else "—",
                f"{100 * hits / queries:.0f}%" if queries else "—",
            )
        parts.append(table)
    return Group(*parts)


def show_status(work_dir: Path, *, watch: bool, interval: float = 2.0, console: Console | None = None) -> None:
    console = console or Console()
    if not watch:
        console.print(Panel(status_renderable(work_dir), title="dataset-task-labeler"))
        return
    with Live(Panel(status_renderable(work_dir), title="dataset-task-labeler"), console=console, refresh_per_second=1) as live:
        try:
            while True:
                time.sleep(interval)
                live.update(Panel(status_renderable(work_dir), title="dataset-task-labeler"))
        except KeyboardInterrupt:
            return
