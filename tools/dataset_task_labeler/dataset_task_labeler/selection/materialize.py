"""Write the selection pool as a dataset: the chosen source rows, in pool order, with the selection's columns.

Each split is a range of pool ranks (``train`` the prefix that is labeled,
``reserve`` the rest). A row keeps every column of its source row unchanged
and gains the columns that say why it was chosen and where it came from.
Files are written in pool order, so reading any prefix of a split gives a
balanced selection, as the pool itself does.
"""

from __future__ import annotations

import collections
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dataset_task_labeler.config import LabelerConfig
from dataset_task_labeler.selection import SELECTION_DIR
from dataset_task_labeler.selection.catalog import catalog_path, write_json
from dataset_task_labeler.selection.pool import pool_path
from dataset_task_labeler.selection.upstream import links_path
from dataset_task_labeler.source import sha256_file, source_root
from dataset_task_labeler.state import RunState


DATASET_DIR = "dataset"
MANIFEST_FILE = "pool_manifest.json"
DEFAULT_SPLITS: tuple[tuple[str, int, int], ...] = (("train", 0, 300_000), ("reserve", 300_000, 600_000))
SELECTION_COLUMNS = pa.schema(
    [
        ("pool_rank", pa.int64()),
        ("topic_id", pa.int32()),
        ("format", pa.string()),
        ("article_id", pa.string()),
        ("source_file", pa.string()),
        ("source_row", pa.int64()),
    ]
)


def dataset_dir(work_dir: Path) -> Path:
    return work_dir / SELECTION_DIR / DATASET_DIR


def _selected(work_dir: Path, start: int, stop: int) -> pa.Table:
    pool = pq.read_table(pool_path(work_dir), columns=["rank", "input_id", "cluster_id", "format"])
    pool = pool.filter(pc.and_(pc.greater_equal(pool["rank"], start), pc.less(pool["rank"], stop))).sort_by("rank")
    catalog = pq.read_table(catalog_path(work_dir), columns=["input_id", "shard_id", "row"])
    links = pq.read_table(links_path(work_dir), columns=["input_id", "article_id"])
    ids = catalog["input_id"].to_numpy()
    positions = np.searchsorted(ids, pool["input_id"].to_numpy())
    if np.any(positions >= len(ids)) or np.any(ids[np.minimum(positions, len(ids) - 1)] != pool["input_id"].to_numpy()):
        raise RuntimeError("pool.parquet names inputs missing from catalog.parquet")
    article = dict(zip(links["input_id"].to_pylist(), links["article_id"].to_pylist(), strict=True))
    return pa.table(
        {
            "pool_rank": pool["rank"],
            "topic_id": pa.array(pool["cluster_id"].to_numpy().astype(np.int32)),
            "format": pool["format"],
            "article_id": pa.array([article.get(value) for value in pool["input_id"].to_pylist()], pa.string()),
            "shard_id": catalog["shard_id"].take(pa.array(positions)),
            "row": catalog["row"].take(pa.array(positions)),
        }
    )


def _rows_for_split(work_dir: Path, config: LabelerConfig, selected: pa.Table, shard_paths: dict[int, str]) -> pa.Table:
    """Source rows of ``selected`` with the selection columns, back in pool order."""

    root = source_root(config.dataset, work_dir)
    parts = []
    shard_ids = selected["shard_id"].to_numpy()
    for shard_id in np.unique(shard_ids):
        positions = np.flatnonzero(shard_ids == shard_id)
        rows = selected["row"].to_numpy()[positions]
        source = pq.read_table(root / shard_paths[int(shard_id)]).take(pa.array(rows, pa.int64()))
        extra = selected.take(pa.array(positions))
        columns = {name: source[name] for name in source.column_names}
        columns.update(
            pool_rank=extra["pool_rank"], topic_id=extra["topic_id"], format=extra["format"], article_id=extra["article_id"],
            source_file=pa.array([shard_paths[int(shard_id)]] * len(positions), pa.string()),
            source_row=pa.array(rows.astype(np.int64)),
        )
        parts.append(pa.table(columns))
    return pa.concat_tables(parts).sort_by("pool_rank")


def build_pool_dataset(
    work_dir: Path,
    config: LabelerConfig,
    *,
    splits: Sequence[tuple[str, int, int]] = DEFAULT_SPLITS,
    rows_per_file: int = 50_000,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Write ``selection/dataset/data/<split>-*.parquet`` and its manifest; returns the manifest."""

    out = dataset_dir(work_dir)
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    for stale in data.glob("*.parquet"):
        stale.unlink()
    with RunState.open(work_dir, read_only=True) as state:
        shard_paths = {shard.shard_id: shard.path for shard in state.shards("train")}
    manifest: dict[str, Any] = {
        "format": "dataset-task-labeler/pool-dataset-v1",
        "source": {"repo_id": config.dataset.repo_id, "revision": config.dataset.revision},
        "splits": {},
        "files": [],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for split, start, stop in splits:
        selected = _selected(work_dir, start, stop)
        if not selected.num_rows:
            raise RuntimeError(f"split {split} is empty: the pool has no ranks in [{start}, {stop})")
        table = _rows_for_split(work_dir, config, selected, shard_paths)
        count = max(1, -(-table.num_rows // rows_per_file))
        for index in range(count):
            part = table.slice(index * rows_per_file, rows_per_file)
            path = data / f"{split}-{index:05d}-of-{count:05d}.parquet"
            pq.write_table(part, path, compression="zstd", row_group_size=10_000)
            manifest["files"].append({"path": f"data/{path.name}", "split": split, "rows": part.num_rows, "sha256": sha256_file(path), "size": path.stat().st_size})
        ranks = table["pool_rank"].to_numpy()
        manifest["splits"][split] = {
            "rows": table.num_rows,
            "pool_ranks": [int(ranks.min()), int(ranks.max())],
            "sources": dict(collections.Counter(table["__source__"].to_pylist()).most_common()) if "__source__" in table.column_names else {},
            "formats": dict(collections.Counter(table["format"].to_pylist()).most_common()),
            "topics": int(len(np.unique(table["topic_id"].to_numpy()))),
            "median_chars": int(np.median(pc.utf8_length(table["text"]).to_numpy())) if "text" in table.column_names else None,
        }
        log(f"pool: split {split} com {table.num_rows:,} linhas em {count} arquivos".replace(",", "."))
    write_json(manifest, out / MANIFEST_FILE)
    return manifest


def manifest_digest(manifest: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode("utf-8")).hexdigest()


def _n(value: float | int) -> str:
    return f"{int(value):,}".replace(",", ".")


def _pct(value: float) -> str:
    return f"{100 * value:.1f}".replace(".", ",") + "%"


def _read(work_dir: Path, name: str) -> dict[str, Any]:
    path = work_dir / SELECTION_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def render_pool_card(work_dir: Path, manifest: dict[str, Any], *, title: str, upcoming: str) -> str:
    """Dataset card (pt-BR) with provenance, method and composition, all read from the selection's reports."""

    pool, topics, embed = _read(work_dir, "pool.json"), _read(work_dir, "topics.json"), _read(work_dir, "embeddings/embeddings.json")
    upstream, families = _read(work_dir, "upstream.json"), _read(work_dir, "families.json")
    source = manifest["source"]
    splits = manifest["splits"]
    total = sum(split["rows"] for split in splits.values())
    settings = pool.get("settings", {})
    lines = [
        "---",
        "language:",
        "- pt",
        "license: other",
        f"pretty_name: {title}",
        "task_categories:",
        "- text-generation",
        "size_categories:",
        "- 100K<n<1M" if total < 1_000_000 else "- 1M<n<10M",
        "configs:",
        "- config_name: default",
        "  data_files:",
        *[line for name in splits for line in (f"  - split: {name}", f"    path: data/{name}-*")],
        "---",
        "",
        f"# {title}",
        "",
        f"Seleção de {_n(total)} documentos do [{source['repo_id'].split('/')[-1]}](https://huggingface.co/datasets/{source['repo_id']}) "
        f"(revisão `{source['revision']}`), escolhidos para gerar instruções de SFT com a maior diversidade possível de assunto e de "
        "formato. Nenhum assunto se repete: cada documento é a única versão escolhida do seu artigo ou texto.",
        "",
        "## Splits",
        "",
        "| Split | Documentos | Posições no pool (`pool_rank`) | Uso |",
        "|---|---:|---|---|",
    ]
    uses = {"train": "recebe a coluna `sft_applicable_tasks` numa revisão futura", "reserve": "reserva na mesma ordem, para ampliar a seleção sem refazê-la"}
    for name, split in splits.items():
        low, high = split["pool_ranks"]
        lines.append(f"| `{name}` | {_n(split['rows'])} | {_n(low)} a {_n(high)} | {uses.get(name, '')} |")
    lines += [
        "",
        "Os documentos estão na ordem do pool: qualquer começo de um split é, por si só, uma seleção equilibrada entre os temas.",
        "",
        "## Como foram escolhidos",
        "",
        f"1. **Versões do mesmo artigo.** As {_n(upstream.get('rewrites', 0))} reescritas da Wikipedia do conjunto de origem foram ligadas "
        f"ao artigo de onde vieram pelo texto exato em `{upstream.get('upstream_repo') or 'br-llm-data/wikipedia_rephrase_pt'}` "
        f"(revisão `{upstream.get('upstream_revision', '')}`): {_n(families.get('article_families', 0))} artigos, quase todos com os nove estilos.",
        f"2. **Quase duplicatas.** Um representante por família foi codificado com `{embed.get('model', '')}` "
        f"(revisão `{embed.get('revision', '')}`, {embed.get('max_tokens', '')} tokens iniciais). Famílias de um mesmo tema com similaridade "
        f"de cosseno de pelo menos {str(topics.get('threshold', '')).replace('.', ',')} viraram uma só unidade, sobretudo páginas da Wikipedia "
        f"repetidas dentro da Carolina. Restaram {_n(topics.get('units', 0))} unidades.",
        f"3. **Temas.** Os representantes foram agrupados em {_n(topics.get('clusters', 0))} temas (k-means esférico). Cada tema recebe uma cota "
        f"proporcional ao seu número de unidades elevado a {str(settings.get('alpha', '')).replace('.', ',')}: temas pequenos ganham relativamente "
        "mais espaço, e temas grandes e repetitivos relativamente menos.",
        "4. **Uma versão por unidade**, escolhida para equilibrar os formatos (artigo original e nove estilos de reescrita). Documentos da "
        "Carolina mantêm o seu gênero.",
        f"5. **Tamanho.** Só entram textos de {_n(settings.get('min_chars', 0))} a {_n(settings.get('max_chars', 0))} caracteres.",
        f"6. **Ordem.** Os temas são intercalados na proporção das cotas (semente {settings.get('seed', '')}).",
        "",
        "## Composição",
        "",
        "| | " + " | ".join(f"`{name}`" for name in splits) + " |",
        "|---|" + "---:|" * len(splits),
    ]
    sources = sorted({key for split in splits.values() for key in split["sources"]})
    for key in sources:
        lines.append(f"| {key} | " + " | ".join(_pct(split["sources"].get(key, 0) / split["rows"]) for split in splits.values()) + " |")
    lines.append("| temas cobertos | " + " | ".join(_n(split["topics"]) for split in splits.values()) + " |")
    lines.append("| mediana de caracteres | " + " | ".join(_n(split["median_chars"] or 0) for split in splits.values()) + " |")
    chosen, baseline = pool.get("pool", {}), pool.get("random_sample_same_size", {})
    if chosen and baseline:
        lines += [
            "",
            f"Comparação com uma amostra aleatória do mesmo tamanho ({_n(chosen['documents'])} documentos, os dois splits juntos):",
            "",
            "| | Seleção | Amostra aleatória |",
            "|---|---:|---:|",
            f"| documentos que repetem um assunto já escolhido | {_n(chosen['repeated_units'])} | {_n(baseline['repeated_units'])} |",
            f"| uniformidade entre os temas (entropia, máximo {np.log2(max(topics.get('clusters', 1), 1)):.0f} bits) | "
            f"{chosen['topic_entropy_bits']:.2f} | {baseline['topic_entropy_bits']:.2f} |".replace(".", ","),
            f"| maior tema | {_pct(chosen['largest_topic_share'])} | {_pct(baseline['largest_topic_share'])} |",
        ]
    formats = collections.Counter()
    for split in splits.values():
        formats.update(split["formats"])
    lines += [
        "",
        "Formatos nos dois splits: " + ", ".join(f"`{name}` {_n(count)}" for name, count in formats.most_common()) + ".",
        "",
        "## Colunas",
        "",
        "Todas as colunas do conjunto de origem, sem alteração, e estas:",
        "",
        "| Coluna | Conteúdo |",
        "|---|---|",
        "| `pool_rank` | posição do documento no pool (0 é o primeiro) |",
        f"| `topic_id` | tema do documento (0 a {_n(topics.get('clusters', 1) - 1)}) |",
        "| `format` | `original`, o estilo de reescrita (`faq_pt`, `table_pt`, …) ou `carolina:<gênero>` |",
        "| `article_id` | id do artigo de origem em `wikipedia_rephrase_pt`, para reescritas; vazio nos demais |",
        f"| `source_file`, `source_row` | arquivo e linha do conjunto de origem, na revisão `{source['revision']}` |",
        "",
        "## Licenças",
        "",
        "Conjunto composto. Os artigos da Wikipedia e as suas reescritas seguem a licença da Wikipedia (CC BY-SA), com atribuição e "
        "compartilhamento pela mesma licença. Os documentos da Carolina trazem a licença de cada documento no cabeçalho TEI da coluna "
        "`meta`. Confira a licença de cada componente antes de redistribuir.",
        "",
        "## Próximos passos",
        "",
        upcoming,
        "",
    ]
    return "\n".join(lines)
