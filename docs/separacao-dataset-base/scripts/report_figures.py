"""Figures for report.tex (PNG, 200 dpi), drawn from the run's artifacts and report_data.json."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

S = Path("/tmp/claude-1012/-home-matheuscm-sft-dataset-creator/e19dd852-f9db-4616-aa10-b841267d0770/scratchpad")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
D = json.loads((S / "report_data.json").read_text())

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
MUTED, INK, INK2, GRID, AXIS = "#c2c2c2", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
WASH = "#eaf2fc"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def br(value: float, digits: int = 1) -> str:
    return f"{value:,.{digits}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


def timeline():
    items = [
        ("27/11", "Plano e ferramenta", "Plano aprovado; dataset-task-labeler criado com CLI, checkpoints em SQLite e testes."),
        ("27/11", "Preparação do corpus", "5.908.040 linhas baixadas e conferidas por sha256; 17 duplicatas; 8.291 documentos longos."),
        ("27/11", "Formato de saída", "A máscara de 25 dígitos degenera (72% de saídas idênticas); adotado o formato nomeado."),
        ("28/11", "Piloto", "Seis candidatos Qwen medidos em 10 mil linhas; Gemma 31B como revisor; 410 documentos."),
        ("28/11", "Referência automática", "GPT anota os 410 documentos (US$ 66,84). Nenhuma configuração Qwen atinge a meta."),
        ("28/11", "Teste do Muse Glimmer", "Único a passar: precisão 0,956 e recall 0,910. Rotular o corpus inteiro levaria 36 dias."),
        ("28/11", "Mudança de estratégia", "4,2 milhões de instruções pedem ~217 mil documentos: rotular um pool diverso, não o corpus."),
        ("28/11", "Seleção por diversidade", "Famílias exatas, embeddings de 1,7 milhão de representantes, 4.096 temas, pool de 600 mil."),
        ("28/11", "Muse dentro da ferramenta", "Aprovado na avaliação oficial; catálogo atualizado para as 25 tarefas da versão 2."),
        ("28/11", "Publicação do pool", "br-llm-data/cutia-sft-base-pool-v1 no Hugging Face, com acesso controlado."),
        ("próximo", "Rotulação", "300 mil documentos em ~45 horas; rótulos entram como nova revisão do repositório."),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 7.4))
    ax.axis("off")
    n = len(items)
    ys = np.linspace(n - 1, 0, n)
    ax.plot([0.9, 0.9], [ys[-1] - 0.3, ys[0] + 0.3], color=AXIS, linewidth=1.2, zorder=1)
    for y, (date, title, text) in zip(ys, items):
        future = date == "próximo"
        ax.scatter([0.9], [y], s=60, color="white" if future else BLUE, edgecolor=BLUE if not future else INK2, linewidth=1.5, zorder=3)
        ax.text(0.65, y, date, ha="right", va="center", color=INK2, fontsize=8.5)
        ax.text(1.15, y + 0.13, title, ha="left", va="center", color=INK, fontsize=9.5, fontweight="bold")
        ax.text(1.15, y - 0.2, text, ha="left", va="center", color=INK2, fontsize=8, wrap=True)
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.7, n - 0.3)
    save(fig, "fig_timeline.png")


def pipeline():
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.4)
    boxes = [
        (0.1, 2.6, "Corpus HIGH", "5,9 milhões de linhas da\nWikipedia e da Carolina"),
        (3.5, 2.6, "Seleção por diversidade", "famílias, quase duplicatas,\n4.096 temas, cotas"),
        (6.9, 2.6, "Pool publicado", "300 mil (train) +\n300 mil (reserva)"),
        (6.9, 0.3, "Rotulação (Muse)", "25 tarefas por documento,\nsaída restrita por gramática"),
        (3.5, 0.3, "Revisão (Gemma)", "só os casos incertos\n(~1% dos documentos)"),
        (0.1, 0.3, "Gerador de SFT", "pares documento × tarefa\na partir da coluna de rótulos"),
    ]
    width, height = 3.0, 1.5
    for x, y, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor=WASH, edgecolor=BLUE, linewidth=1.0))
        ax.text(x + width / 2, y + height - 0.38, title, ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
        ax.text(x + width / 2, y + 0.55, body, ha="center", va="center", fontsize=7.5, color=INK2, linespacing=1.3)
    arrow = dict(arrowstyle="-|>", mutation_scale=11, color=INK2, linewidth=1.0)
    ax.add_patch(FancyArrowPatch((3.1, 3.35), (3.5, 3.35), **arrow))
    ax.add_patch(FancyArrowPatch((6.5, 3.35), (6.9, 3.35), **arrow))
    ax.add_patch(FancyArrowPatch((8.4, 2.6), (8.4, 1.8), **arrow))
    ax.add_patch(FancyArrowPatch((6.9, 1.05), (6.5, 1.05), **arrow))
    ax.add_patch(FancyArrowPatch((3.5, 1.05), (3.1, 1.05), **arrow))
    save(fig, "fig_pipeline.png")


def formats():
    names = ["máscara", "lista de ids", "nomeado"]
    constant = [72, 22, 1.7]
    speed = [4.69, 3.85, 2.61]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.2))
    for ax, values, title, fmt in ((axes[0], constant, "Saídas idênticas entre documentos (%)", lambda v: br(v, 1 if v < 10 else 0) + "%"),
                                   (axes[1], speed, "Documentos por segundo (1 GPU)", lambda v: br(v, 2))):
        bars = ax.barh(names, values, color=BLUE, height=0.55)
        ax.invert_yaxis()
        ax.set_title(title, loc="left")
        grid(ax)
        for bar, value in zip(bars, values):
            ax.text(bar.get_width() + max(values) * 0.02, bar.get_y() + bar.get_height() / 2, fmt(value), va="center", fontsize=8, color=INK)
        ax.set_xlim(0, max(values) * 1.25)
    fig.tight_layout()
    save(fig, "fig_formats.png")


def precision_recall():
    labels = {
        "qwen3-8b-fp8/named": "Qwen3-8B nomeado", "qwen3-8b-fp8/ids": "Qwen3-8B ids", "qwen3-8b-fp8/mask": "Qwen3-8B máscara",
        "qwen3-4b-fp8/named": "Qwen3-4B nomeado", "qwen3-4b-fp8/ids": "Qwen3-4B ids", "qwen3-4b-fp8/mask": "Qwen3-4B máscara",
        "gemma4-31b-qat/tp4 (referência local)": "Gemma 4 31B", "muse-glimmer-30b-fp8/named": "Muse Glimmer 30B",
    }
    offsets = {"Qwen3-8B nomeado": (6, -10), "Qwen3-4B nomeado": (6, 4), "Gemma 4 31B": (-8, -12), "Qwen3-8B ids": (6, 2),
               "Qwen3-8B máscara": (-8, -9), "Qwen3-4B ids": (8, -4), "Qwen3-4B máscara": (-8, 3), "Muse Glimmer 30B": (8, 4)}
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.add_patch(plt.Rectangle((0.90, 0.85), 0.12, 0.2, color=WASH, zorder=0))
    ax.axvline(0.90, color=AXIS, linewidth=0.8, zorder=1)
    ax.axhline(0.85, color=AXIS, linewidth=0.8, zorder=1)
    ax.text(0.905, 1.005, "meta: precisão ≥ 0,90 e recall ≥ 0,85", fontsize=7.8, color=INK2, va="top")
    for key, label in labels.items():
        row = D["auto"][key]
        muse = key.startswith("muse")
        ax.scatter(row["cp"], row["cr"], s=70 if muse else 32, color=BLUE if muse else MUTED, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(label, (row["cp"], row["cr"]), textcoords="offset points", xytext=offsets.get(label, (6, 4)),
                    ha="right" if offsets.get(label, (6, 4))[0] < 0 else "left", fontsize=8, color=INK if muse else INK2,
                    fontweight="bold" if muse else "normal")
    ax.set_xlim(0.86, 1.0)
    ax.set_ylim(0.6, 1.01)
    ax.set_xlabel("precisão macro (conservadora)")
    ax.set_ylabel("recall macro (conservador)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: br(v, 2)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: br(v, 2)))
    grid(ax, "both")
    save(fig, "fig_precision_recall.png")


def speed():
    rows = [("Qwen3-8B nomeado", 12.5, 5.68), ("Qwen3-4B máscara", 30.0, 2.84), ("Gemma 4 31B (2×TP2)", 2.54, 5_908_023 / 2.54 / 86400), ("Muse Glimmer 30B", 1.89, 36.6)]
    names = [r[0] for r in rows]
    corpus = [r[2] for r in rows]
    pool = [300_000 / r[1] / 86400 for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3))
    for ax, values, title in ((axes[0], corpus, "Corpus inteiro (dias)"), (axes[1], pool, "Pool de 300 mil (dias)")):
        colors = [BLUE if name.startswith("Muse") else MUTED for name in names]
        bars = ax.barh(names, values, color=colors, height=0.55)
        ax.invert_yaxis()
        ax.set_title(title, loc="left")
        grid(ax)
        for bar, value in zip(bars, values):
            ax.text(bar.get_width() + max(values) * 0.02, bar.get_y() + bar.get_height() / 2, br(value, 1 if value >= 1 else 2), va="center", fontsize=8, color=INK)
        ax.set_xlim(0, max(values) * 1.22)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p, digits=0 if max(values) > 5 else 1: br(v, digits)))
    axes[1].set_yticklabels([])
    fig.tight_layout()
    save(fig, "fig_speed.png")


def tasks():
    order = ["timeline", "concept_explanation", "taxonomy", "didactic_explanation", "multiple_choice_exact", "causal_multiple_choice",
             "brazilian_cultural_choice", "sentiment_exact", "intent_classification"]
    systems = [("muse-glimmer-30b-fp8/named", "Muse Glimmer 30B", BLUE), ("qwen3-8b-fp8/named", "Qwen3-8B nomeado", ORANGE),
               ("gemma4-31b-qat/tp4 (referência local)", "Gemma 4 31B", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 4.2), sharey=True)
    y = np.arange(len(order))
    for ax, metric, title in ((axes[0], "precision", "Precisão por tarefa"), (axes[1], "recall", "Recall por tarefa")):
        for offset, (key, label, color) in zip((-0.27, 0, 0.27), systems):
            values = [D["auto"][key]["tasks"][task][metric] or 0 for task in order]
            ax.barh(y + offset, values, height=0.25, color=color, label=label)
        ax.set_xlim(0, 1)
        ax.set_title(title, loc="left")
        grid(ax)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: br(v, 1)))
    axes[0].set_yticks(y, order, fontsize=8)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig_tasks.png")


def versions():
    hist = {int(k): v for k, v in D["families"]["versions_per_article"].items()}
    keys = list(range(1, 10))
    values = [hist.get(k, 0) for k in keys] + [sum(v for k, v in hist.items() if k >= 10)]
    labels = [str(k) for k in keys] + ["10+"]
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    bars = ax.bar(labels, values, color=BLUE, width=0.6)
    for bar, value in zip(bars, values):
        if value > 2000:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4000, br(value, 0), ha="center", fontsize=7.5, color=INK)
    ax.set_xlabel("versões do mesmo artigo presentes no corpus")
    ax.set_ylabel("artigos")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: "0" if v == 0 else br(v / 1000, 0) + " mil"))
    grid(ax, "y")
    save(fig, "fig_versions.png")


def neighbours():
    arrays = np.load(S / "neighbour_arrays.npz")
    series = [("carolina_wp_to_wiki", "página da pt.wikipedia na Carolina → Wikipedia do HIGH", BLUE),
              ("article_to_article", "dois artigos distintos (reescritas)", ORANGE),
              ("original_to_article", "original da Wikipedia → reescrita mais próxima", AQUA)]
    bins = np.linspace(0.3, 1.0, 71)
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for key, label, color in series:
        values = arrays[key]
        hist, edges = np.histogram(np.clip(values, bins[0], bins[-1] - 1e-9), bins=bins)
        ax.stairs(hist / hist.sum(), edges, color=color, linewidth=1.6, label=label)
    top = ax.get_ylim()[1]
    for x, text, height in ((0.92, "adotado: 0,92", 0.97), (0.593, "calibrado e descartado: 0,593", 0.62)):
        ax.axvline(x, color=INK2, linewidth=0.9)
        ax.text(x - 0.006, top * height, text, ha="right", va="top", fontsize=7.5, color=INK2)
    ax.set_xlabel("similaridade de cosseno com o vizinho mais próximo no mesmo tema")
    ax.set_ylabel("fração dos pares")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: br(v, 1)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: br(100 * v, 0) + "%"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=7.5)
    grid(ax, "y")
    save(fig, "fig_neighbours.png")


def embedding_map():
    points = pd.read_csv(S / "embedding-map/points.csv", keep_default_na=False)
    macros = pd.read_csv(S / "embedding-map/macros.csv")
    names = dict(zip(macros["macro"], macros["name"]))
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 10.2))
    kinds = [("Wikipedia original", BLUE), ("Reescrita da Wikipedia", ORANGE), ("Carolina", AQUA)]
    rng = np.random.default_rng(0)
    order = rng.permutation(len(points))
    shuffled = points.iloc[order]
    ax = axes[0]
    for kind, color in kinds:
        part = shuffled[shuffled["kind"] == kind]
        ax.scatter(part["x"], part["y"], s=0.6, color=color, alpha=0.45, linewidths=0, label=kind, rasterized=True)
    ax.set_title("(a) Cor por fonte do documento", loc="left")
    legend = ax.legend(loc="lower left", markerscale=12, fontsize=8)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    ax = axes[1]
    out = points[points["in_pool"] == 0]
    inside = points[points["in_pool"] == 1]
    ax.scatter(out["x"], out["y"], s=0.6, color=MUTED, alpha=0.5, linewidths=0, label="fora do pool", rasterized=True)
    ax.scatter(inside["x"], inside["y"], s=0.8, color=BLUE, alpha=0.6, linewidths=0, label="assunto entre os 300 mil do pool", rasterized=True)
    ax.set_title("(b) Assuntos que entraram no pool", loc="left")
    legend = ax.legend(loc="lower left", markerscale=12, fontsize=8)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    centers = points.groupby("macro")[["x", "y"]].median()
    sizes = points.groupby("macro").size().sort_values(ascending=False)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        placed = []
        span = ax.get_ylim()[1] - ax.get_ylim()[0]
        width = ax.get_xlim()[1] - ax.get_xlim()[0]
        moves = [(dx, dy) for dy in (0, 0.025, -0.025, 0.05, -0.05, 0.075, -0.075) for dx in (0, -0.08, 0.08, -0.16, 0.16)]
        for macro in sizes.index:
            x, y = centers.loc[macro]
            label = names.get(macro, str(macro))
            text = ax.text(x, y, label, ha="center", va="center", fontsize=6.8, color=INK, zorder=5)
            text.set_path_effects([effects.withStroke(linewidth=2.6, foreground="white")])
            best, best_overlap = (x, y), None
            for dx, dy in moves:
                text.set_position((x + dx * width, y + dy * span))
                box = text.get_window_extent(renderer).expanded(1.06, 1.3)
                overlap = sum(max(0, min(box.x1, o.x1) - max(box.x0, o.x0)) * max(0, min(box.y1, o.y1) - max(box.y0, o.y0)) for o in placed)
                if best_overlap is None or overlap < best_overlap:
                    best, best_overlap = text.get_position(), overlap
                if overlap == 0:
                    break
            text.set_position(best)
            placed.append(text.get_window_extent(renderer).expanded(1.06, 1.3))
    fig.tight_layout()
    save(fig, "fig_map.png")


def pool_vs_random():
    pool, random = D["pool"]["pool"], D["pool"]["random_sample_same_size"]
    sources = [("wikipedia_rephrase_pt", "reescritas"), ("wikipedia", "originais"), ("carolina", "Carolina")]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    y = np.arange(len(sources))
    for offset, data, label, color in ((-0.18, pool, "seleção (pool)", BLUE), (0.18, random, "amostra aleatória", MUTED)):
        total = sum(data["sources"].values())
        values = [data["sources"].get(key, 0) / total for key, _ in sources]
        bars = ax.barh(y + offset, values, height=0.34, color=color, label=label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2, br(100 * value, 0) + "%", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, [label for _key, label in sources])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_title("Composição por fonte (600 mil documentos)", loc="left")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: br(100 * v, 0) + "%"))
    ax.legend(loc="lower right", fontsize=7.5)
    grid(ax)
    ax = axes[1]
    values = [pool["repeated_units"], random["repeated_units"]]
    bars = ax.bar(["seleção", "aleatória"], values, color=[BLUE, MUTED], width=0.55)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3000, br(value, 0), ha="center", fontsize=8, color=INK)
    ax.set_title("Documentos que repetem\num assunto já escolhido", loc="left")
    ax.set_ylim(0, max(values) * 1.2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: "0" if v == 0 else br(v / 1000, 0) + " mil"))
    grid(ax, "y")
    fig.tight_layout()
    save(fig, "fig_pool_random.png")


def quota():
    capacity = np.array(D["quota"]["capacity"], dtype=float)
    chosen = np.array(D["quota"]["chosen"], dtype=float)
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.scatter(capacity, chosen, s=5, color=MUTED, alpha=0.7, linewidths=0, label="temas (um ponto cada)", rasterized=True)
    xs = np.linspace(capacity.min(), capacity.max(), 200)
    proportional = 300_000 * xs / capacity.sum()
    sqrt = 300_000 * np.sqrt(xs) / np.sqrt(capacity).sum()
    ax.plot(xs, proportional, color=ORANGE, linewidth=1.6, label="cota proporcional ao tamanho")
    ax.plot(xs, sqrt, color=BLUE, linewidth=1.8, label="cota usada: raiz quadrada do tamanho")
    ax.set_xlabel("assuntos (unidades) no tema")
    ax.set_ylabel("documentos escolhidos nos 300 mil")
    ax.legend(loc="upper left", fontsize=7.5)
    grid(ax, "both")
    save(fig, "fig_quota.png")


if __name__ == "__main__":
    for draw in (timeline, pipeline, formats, precision_recall, speed, tasks, versions, neighbours, embedding_map, pool_vs_random, quota):
        draw()
        print("ok", draw.__name__)
