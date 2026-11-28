from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import README, fake_config

from dataset_task_labeler.config import LabelerConfig, save_config
from dataset_task_labeler.engine import NullUI, prepare
from dataset_task_labeler.selection.catalog import build_catalog, catalog_path, provenance, text_hash
from dataset_task_labeler.selection.grouping import build_families, families_path, repeated_picks
from dataset_task_labeler.selection.upstream import UpstreamSource, link_upstream, links_path
from dataset_task_labeler.state import RunState


STYLES = ("faq_pt", "table_pt", "math_pt")
SCHEMA = pa.schema(
    [(name, pa.string()) for name in ("meta", "text", "__target__", "__domain__", "__source__")]
    + [("__perplexity__", pa.float64())]
    + [(name, pa.string()) for name in ("id", "title", "subset", "prompt_id")]
)
TEI = (
    "'<teiHeader xmlns=\"http://www.tei-c.org/ns/1.0\">\\n<title>{record}</title>\\n<title>{publication}</title>\\n"
    "<licence target=\"https://creativecommons.org/licenses/by/4.0/\"/>\\n<ref target=\"{url}\"/></teiHeader>'"
)


def _rewrite(article: int, style: str) -> str:
    return f"Reescrita {style} do artigo {article}: fatos de {1900 + article} sobre o tema {article}."


def _row(text: str, source: str, *, title: str = "", style: str = "", domain: str | None = None, meta: str = "", target: str = "") -> dict:
    return {
        "meta": meta, "text": text, "__target__": target, "__domain__": domain or source, "__source__": source,
        "__perplexity__": None, "id": hashlib.md5(text.encode()).hexdigest(), "title": title,
        "subset": style or "default", "prompt_id": style,
    }


def _high_rows() -> list[dict]:
    rows = [_row(f"Texto original do artigo {article}.", "wikipedia", title=f"Artigo {article}") for article in range(3)]
    rows += [_row(_rewrite(article, style), "wikipedia_rephrase_pt", style=style) for article in range(4) for style in STYLES if (article, style) != (3, "math_pt")]
    rows.append(_row("Reescrita faq_pt que não existe na origem.", "wikipedia_rephrase_pt", style="faq_pt"))
    rows.append(_row("Notícia sobre chuvas no Rio Grande do Sul.", "carolina", domain="Journalistic", target="#DATASETS_AND_OTHER_CORPORA",
                     meta=TEI.format(record="DAT000001a", publication="Folha de São Paulo", url="https://www.kaggle.com/x/news")))
    rows.append(_row("Arduino é uma plataforma de desenvolvimento.", "carolina", domain="Instructional", target="#WIKIS",
                     meta=TEI.format(record="WIK000002b", publication="", url="https://pt.wikibooks.org/wiki?curid=41377")))
    rows.append(dict(rows[4]))  # an exact duplicate row of a rewrite
    return rows


def _write_dataset(root: Path) -> int:
    data = root / "data"
    data.mkdir(parents=True)
    rows = _high_rows()
    half = len(rows) // 2
    pq.write_table(pa.Table.from_pylist(rows[:half], schema=SCHEMA), data / "train-00000-of-00002.parquet")
    pq.write_table(pa.Table.from_pylist(rows[half:], schema=SCHEMA), data / "train-00001-of-00002.parquet")
    validation = [_row(f"Validação {index}.", "wikipedia", title=f"V{index}") for index in range(9)]
    pq.write_table(pa.Table.from_pylist(validation, schema=SCHEMA), data / "validation-00000-of-00001.parquet")
    (root / "README.md").write_text(README.format(train=len(rows), validation=9), encoding="utf-8")
    return len(rows)


def _write_upstream(root: Path) -> None:
    for style in STYLES:
        (root / style).mkdir(parents=True)
        texts = [_rewrite(article, style) for article in range(4)] + [f"Reescrita {style} só na origem."]
        ids = [f"art-{article}" for article in range(4)] + ["art-upstream-only"]
        pq.write_table(pa.table({"id": ids, "title": [None] * len(ids), "text": texts, "subset": [style] * len(ids), "prompt_id": [style] * len(ids)}),
                       root / style / "train-00000-of-00001.parquet")
    (root / "original").mkdir()
    pq.write_table(pa.table({"id": ["page_id_1"], "title": ["Artigo 0"], "text": ["Texto original do artigo 0."]}), root / "original" / "train-00000-of-00001.parquet")


@pytest.fixture
def selection_dir(tmp_path: Path) -> tuple[Path, LabelerConfig, Path]:
    rows = _write_dataset(tmp_path / "dataset")
    _write_upstream(tmp_path / "upstream")
    config = fake_config(tmp_path / "dataset", tmp_path, train_rows=rows)
    work_dir = tmp_path / "work"
    save_config(config, work_dir)
    with RunState.open(work_dir) as state:
        prepare(work_dir, config, state, ui=NullUI())
    return work_dir, config, tmp_path / "upstream"


def test_provenance_reads_the_source_url_and_publication() -> None:
    meta = TEI.format(record="DAT1", publication="Jornal da USP", url="https://jornal.usp.br/ciencias/x/")
    assert provenance(meta) == ("https://jornal.usp.br/ciencias/x/", "jornal.usp.br", "Jornal da USP")
    assert provenance("") == (None, None, None)


def test_catalog_describes_each_input_by_its_first_occurrence(selection_dir: tuple[Path, LabelerConfig, Path]) -> None:
    work_dir, config, _upstream = selection_dir
    summary = build_catalog(work_dir, config, workers=2, log=lambda _message: None)
    catalog = pq.read_table(catalog_path(work_dir)).to_pylist()
    rows = _high_rows()
    assert summary["inputs"] == len(catalog) == len(rows) - 1 and summary["rows"] == len(rows)
    duplicate = next(entry for entry in catalog if entry["n_rows"] == 2)
    assert duplicate["text_sha"] == text_hash(rows[4]["text"]) and duplicate["style"] == rows[4]["prompt_id"]
    news = next(entry for entry in catalog if entry["genre"] == "Journalistic")
    assert (news["host"], news["publication"], news["target"]) == ("www.kaggle.com", "Folha de São Paulo", "#DATASETS_AND_OTHER_CORPORA")
    wiki = next(entry for entry in catalog if entry["genre"] == "Instructional")
    assert wiki["host"] == "pt.wikibooks.org" and wiki["publication"] is None
    original = next(entry for entry in catalog if entry["source"] == "wikipedia")
    assert original["style"] is None and original["url"] is None


def test_rewrites_link_to_their_article_and_families_group_them(selection_dir: tuple[Path, LabelerConfig, Path]) -> None:
    work_dir, config, upstream = selection_dir
    build_catalog(work_dir, config, workers=2, log=lambda _message: None)
    summary = link_upstream(work_dir, source=UpstreamSource(local_dir=upstream), workers=2, log=lambda _message: None)
    assert summary["rewrites"] == 12 and summary["linked"] == 11 and summary["articles"] == 4
    assert summary["style_mismatches"] == 0 and summary["per_style"]["math_pt"]["linked"] == 3
    catalog = {entry["input_id"]: entry for entry in pq.read_table(catalog_path(work_dir)).to_pylist()}
    for link in pq.read_table(links_path(work_dir)).to_pylist():
        entry = catalog[link["input_id"]]
        assert link["upstream_style"] == entry["style"]
        assert entry["text_sha"] == text_hash(_rewrite(int(link["article_id"].split("-")[1]), entry["style"]))

    again = link_upstream(work_dir, source=UpstreamSource(local_dir=upstream), workers=2, log=lambda _message: None)
    assert again["linked"] == summary["linked"]
    other = upstream.parent / "other-upstream"
    upstream.rename(other)
    with pytest.raises(RuntimeError, match="--redo"):
        link_upstream(work_dir, source=UpstreamSource(local_dir=other), workers=1, log=lambda _message: None)
    other.rename(upstream)

    families = build_families(work_dir, sample_sizes=(4,), log=lambda _message: None)
    assert families["article_families"] == 4 and families["versions_per_article"] == {"2": 1, "3": 3}
    assert families["article_families_with_a_repeated_style"] == 0
    assert families["singleton_families_by_source"] == {"wikipedia": 3, "wikipedia_rephrase_pt": 1, "carolina": 2}
    table = pq.read_table(families_path(work_dir)).to_pylist()
    by_input = {row["input_id"]: row for row in table}
    linked = {link["input_id"]: link["article_id"] for link in pq.read_table(links_path(work_dir)).to_pylist()}
    for article in {value for value in linked.values()}:
        members = {by_input[input_id]["family_id"] for input_id, value in linked.items() if value == article}
        assert len(members) == 1
    assert len({row["family_id"] for row in table}) == families["families"] == 4 + 6


def test_repeated_picks_matches_a_direct_expectation() -> None:
    import numpy as np

    # One family of two members sampled at f: E[picks] − P(picked) = 2f − (1 − (1 − f)²) = f².
    assert repeated_picks(np.array([2]), 0.3) == pytest.approx(0.09)
    assert repeated_picks(np.array([1, 1, 1]), 0.5) == pytest.approx(0.0)


def test_select_command_runs_every_phase(selection_dir: tuple[Path, LabelerConfig, Path]) -> None:
    from typer.testing import CliRunner

    from dataset_task_labeler.cli import app

    work_dir, _config, upstream = selection_dir
    result = CliRunner().invoke(app, ["select", "--work-dir", str(work_dir), "--upstream-dir", str(upstream), "--workers", "2",
                                      "--embed-backend", "hash", "--gpu", "0", "--clusters", "3", "--device", "cpu",
                                      "--min-chars", "10", "--train-size", "4", "--reserve-size", "4"])
    assert result.exit_code == 0, result.output
    assert families_path(work_dir).exists() and "Artefatos" in result.output and "unidades de" in result.output
    assert (work_dir / "selection" / "dataset" / "README.md").exists()
    rerun = CliRunner().invoke(app, ["select", "--work-dir", str(work_dir), "--phase", "families"])
    assert rerun.exit_code == 0 and "já concluída" in rerun.output


def test_an_upstream_file_that_keeps_failing_stops_with_an_error(tmp_path: Path) -> None:
    from dataset_task_labeler.selection.upstream import UpstreamFile, _fetch, _Job

    job = _Job(
        file=UpstreamFile(style="faq_pt", path="faq_pt/missing.parquet"), local_dir=str(tmp_path / "nowhere"), repo="x/y",
        revision="local", token=None, download_dir=str(tmp_path / "dl"), output=str(tmp_path / "dl" / "out.parquet"), use_xet=False,
    )
    messages: list[str] = []
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        _fetch(job, timeout=60, attempts=2, log=messages.append)
    assert len(messages) == 2 and all("falhou" in message for message in messages)


def test_kmeans_and_near_duplicates_on_crafted_vectors() -> None:
    import numpy as np

    from dataset_task_labeler.selection.topics import near_duplicate_pairs, spherical_kmeans

    rng = np.random.default_rng(0)
    centers = np.eye(8, dtype=np.float32)[:2]
    points = np.concatenate([centers[0] + 0.05 * rng.standard_normal((20, 8)), centers[1] + 0.05 * rng.standard_normal((20, 8))]).astype(np.float32)
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    assignment, similarity = spherical_kmeans(points, 2, iterations=10, seed=1, device="cpu", batch=7)
    assert len(set(assignment[:20])) == 1 and len(set(assignment[20:])) == 1 and assignment[0] != assignment[20]
    assert similarity.min() > 0.9
    vectors = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0.8, 0.6, 0]], dtype=np.float32)
    pairs = near_duplicate_pairs(vectors, np.array([0, 1, 2, 3]), 0.95, device="cpu", block=2)
    assert sorted(map(tuple, pairs.tolist())) == [(0, 1)]


def test_embed_and_topics_run_end_to_end_without_gpus(selection_dir: tuple[Path, LabelerConfig, Path]) -> None:
    import numpy as np

    from dataset_task_labeler.selection.embed import EmbedSettings, embed_representatives, load_calibration, load_embeddings, representatives_path
    from dataset_task_labeler.selection.topics import TopicSettings, run_topics, topics_path

    work_dir, config, upstream = selection_dir
    quiet = lambda _message: None  # noqa: E731
    build_catalog(work_dir, config, workers=2, log=quiet)
    link_upstream(work_dir, source=UpstreamSource(local_dir=upstream), workers=2, log=quiet)
    build_families(work_dir, sample_sizes=(4,), log=quiet)
    settings = EmbedSettings(backend="hash", gpus=(0, 1), chunk_docs=4, calibration_families=3, dimension=16)
    summary = embed_representatives(work_dir, config, settings=settings, log=quiet)
    assert summary["representatives"] == 10 and summary["calibration_pairs"] == 3 and summary["chunks"] == 3
    reps = pq.read_table(representatives_path(work_dir)).to_pylist()
    # faq_pt is the most prose-like style the synthetic articles have, so it represents each of them.
    assert {row["style"] for row in reps if row["source"] == "wikipedia_rephrase_pt"} == {"faq_pt"}
    vectors, families = load_embeddings(work_dir)
    assert vectors.shape == (10, 16) and vectors.dtype == np.float16 and len(set(families.tolist())) == 10
    calibration_vectors, calibration_families = load_calibration(work_dir)
    assert calibration_vectors.shape == (3, 16) and set(calibration_families.tolist()) <= set(families.tolist())
    again = embed_representatives(work_dir, config, settings=settings, log=quiet)
    assert again["representatives"] == 10

    separate = run_topics(work_dir, settings=TopicSettings(clusters=3, iterations=5, threshold=0.999, device="cpu"), log=quiet)
    assert separate["units"] == 10 and separate["families_merged_away"] == 0
    assert set(separate["calibration"]) >= {"threshold", "known_duplicates_merged", "distinct_neighbours_merged"}
    merged = run_topics(work_dir, settings=TopicSettings(clusters=3, iterations=5, threshold=-1.0, device="cpu"), log=quiet)
    topics = pq.read_table(topics_path(work_dir)).to_pylist()
    assert merged["units"] == len({row["cluster_id"] for row in topics}) and len(topics) == 10


def test_allocate_caps_quotas_and_flattens_large_topics() -> None:
    import numpy as np

    from dataset_task_labeler.selection.pool import allocate

    capacity = np.array([1000, 100, 10, 0, 1])
    flat = allocate(capacity, 300, 0.5)
    assert flat.sum() == 300 and np.all(flat <= capacity) and flat[3] == 0
    proportional = allocate(capacity, 300, 1.0)
    assert flat[0] < proportional[0] and flat[1] > proportional[1]
    assert allocate(capacity, 5_000, 0.5).tolist() == capacity.tolist()


def test_pool_takes_one_version_per_unit_and_balances_formats(selection_dir: tuple[Path, LabelerConfig, Path]) -> None:
    from dataset_task_labeler.selection.embed import EmbedSettings, embed_representatives
    from dataset_task_labeler.selection.pool import PoolSettings, build_pool, pool_path
    from dataset_task_labeler.selection.topics import TopicSettings, run_topics

    work_dir, config, upstream = selection_dir
    quiet = lambda _message: None  # noqa: E731
    build_catalog(work_dir, config, workers=2, log=quiet)
    link_upstream(work_dir, source=UpstreamSource(local_dir=upstream), workers=2, log=quiet)
    build_families(work_dir, sample_sizes=(4,), log=quiet)
    embed_representatives(work_dir, config, settings=EmbedSettings(backend="hash", gpus=(0,), chunk_docs=5, calibration_families=2, dimension=16), log=quiet)
    run_topics(work_dir, settings=TopicSettings(clusters=2, iterations=5, threshold=0.999, device="cpu"), log=quiet)
    summary = build_pool(work_dir, settings=PoolSettings(size=100, min_chars=10, max_chars=10_000), log=quiet)
    pool = pq.read_table(pool_path(work_dir)).to_pylist()
    assert len(pool) == summary["pool"]["documents"] == 10 and summary["pool"]["repeated_units"] == 0
    assert [row["rank"] for row in pool] == list(range(10)) and len({row["unit_id"] for row in pool}) == 10
    # Four articles offer faq/table/math versions: balancing spreads them over formats.
    rewrite_formats = [row["format"] for row in pool if row["format"] in ("faq_pt", "table_pt", "math_pt")]
    assert len(set(rewrite_formats)) >= 2
    smaller = build_pool(work_dir, settings=PoolSettings(size=4, min_chars=10, max_chars=10_000), log=quiet)
    assert smaller["pool"]["documents"] == 4


def _built_pool(selection_dir: tuple[Path, LabelerConfig, Path]) -> tuple[Path, LabelerConfig]:
    from dataset_task_labeler.selection.embed import EmbedSettings, embed_representatives
    from dataset_task_labeler.selection.pool import PoolSettings, build_pool
    from dataset_task_labeler.selection.topics import TopicSettings, run_topics

    work_dir, config, upstream = selection_dir
    quiet = lambda _message: None  # noqa: E731
    build_catalog(work_dir, config, workers=2, log=quiet)
    link_upstream(work_dir, source=UpstreamSource(local_dir=upstream), workers=2, log=quiet)
    build_families(work_dir, sample_sizes=(4,), log=quiet)
    embed_representatives(work_dir, config, settings=EmbedSettings(backend="hash", gpus=(0,), chunk_docs=5, calibration_families=2, dimension=16), log=quiet)
    run_topics(work_dir, settings=TopicSettings(clusters=2, iterations=5, threshold=0.999, device="cpu"), log=quiet)
    build_pool(work_dir, settings=PoolSettings(size=100, min_chars=10, max_chars=10_000), log=quiet)
    return work_dir, config


def test_pool_dataset_keeps_source_rows_in_pool_order(selection_dir: tuple[Path, LabelerConfig, Path]) -> None:
    from dataset_task_labeler.selection.materialize import MANIFEST_FILE, build_pool_dataset, dataset_dir, render_pool_card
    from dataset_task_labeler.selection.pool import pool_path

    work_dir, config = _built_pool(selection_dir)
    manifest = build_pool_dataset(work_dir, config, splits=[("train", 0, 4), ("reserve", 4, 10)], rows_per_file=3, log=lambda _m: None)
    assert manifest["splits"]["train"]["rows"] == 4 and manifest["splits"]["reserve"]["rows"] == 6
    folder = dataset_dir(work_dir)
    assert sorted(path.name for path in (folder / "data").glob("train-*.parquet")) == ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"]
    train = pa.concat_tables([pq.read_table(folder / "data" / name) for name in sorted(p.name for p in (folder / "data").glob("train-*"))])
    assert train["pool_rank"].to_pylist() == [0, 1, 2, 3]
    source_root = config.dataset.local_path
    pool = {row["rank"]: row for row in pq.read_table(pool_path(work_dir)).to_pylist()}
    for row in train.to_pylist():
        original = pq.read_table(source_root / row["source_file"]).slice(row["source_row"], 1).to_pylist()[0]
        assert {key: row[key] for key in original} == original
        assert row["topic_id"] == pool[row["pool_rank"]]["cluster_id"] and row["format"] == pool[row["pool_rank"]]["format"]
        assert (row["article_id"] is not None) == (row["__source__"] == "wikipedia_rephrase_pt")
    assert json.loads((folder / MANIFEST_FILE).read_text())["files"][0]["sha256"]
    card = render_pool_card(work_dir, manifest, title="Pool de teste", upcoming="Rótulos depois.")
    assert card.startswith("---\nlanguage:") and "- split: reserve" in card and "## Licenças" in card and "Rótulos depois." in card


class _NotFound(Exception):
    pass


_NotFound.__name__ = "RepositoryNotFoundError"


class _FakeApi:
    def __init__(self, folder: Path, *, existing: dict | None = None, corrupt: bool = False) -> None:
        self.folder, self.existing, self.corrupt, self.calls = folder, existing, corrupt, []
        self.private, self.gated, self.files = True, False, {}

    def dataset_info(self, repo_id: str, files_metadata: bool = False):  # noqa: ANN201
        from types import SimpleNamespace

        if self.existing is None and not self.calls:
            raise _NotFound(repo_id)
        state = self.existing or {}
        siblings = [SimpleNamespace(rfilename=name, size=size, lfs=SimpleNamespace(sha256=sha) if sha else None) for name, (size, sha) in self.files.items()]
        return SimpleNamespace(private=state.get("private", self.private), gated=state.get("gated", self.gated), sha="abc123", siblings=siblings)

    def create_repo(self, repo_id: str, **kwargs) -> None:
        self.calls.append(("create", kwargs.get("private")))

    def upload_large_folder(self, **kwargs) -> None:
        import hashlib

        self.calls.append(("upload",))
        for path in self.folder.rglob("*"):
            if path.is_file():
                name = path.relative_to(self.folder).as_posix()
                sha = hashlib.sha256(path.read_bytes()).hexdigest() if name.endswith(".parquet") else None
                self.files[name] = (path.stat().st_size, ("0" * 64 if self.corrupt else sha) if sha else None)

    def update_repo_settings(self, repo_id: str, **kwargs) -> None:
        self.calls.append(("settings", kwargs))
        self.existing = None
        if "gated" in kwargs:
            self.gated = kwargs["gated"]
        if "private" in kwargs:
            self.private = kwargs["private"]


def test_publish_pool_uploads_private_then_gates_then_opens(selection_dir: tuple[Path, LabelerConfig, Path]) -> None:
    from dataset_task_labeler.selection.materialize import build_pool_dataset, dataset_dir, render_pool_card
    from dataset_task_labeler.selection.publish_pool import PoolPublishError, publish_pool_dataset

    work_dir, config = _built_pool(selection_dir)
    manifest = build_pool_dataset(work_dir, config, splits=[("train", 0, 4), ("reserve", 4, 10)], log=lambda _m: None)
    folder = dataset_dir(work_dir)
    (folder / "README.md").write_text(render_pool_card(work_dir, manifest, title="t", upcoming="u"), encoding="utf-8")
    api = _FakeApi(folder)
    result = publish_pool_dataset(folder, "org/pool", api=api, gated="manual", log=lambda _m: None)
    assert [call[0] for call in api.calls] == ["create", "upload", "settings", "settings"]
    assert api.calls[0] == ("create", True) and api.calls[2][1] == {"repo_type": "dataset", "gated": "manual"}
    assert result["private"] is False and result["gated"] == "manual" and result["files_checked"] == len(manifest["files"])

    with pytest.raises(PoolPublishError, match="public and ungated"):
        publish_pool_dataset(folder, "org/pool", api=_FakeApi(folder, existing={"private": False, "gated": False}), log=lambda _m: None)
    corrupt = _FakeApi(folder, corrupt=True)
    with pytest.raises(PoolPublishError, match="differs"):
        publish_pool_dataset(folder, "org/pool", api=corrupt, log=lambda _m: None)
    assert not any(call[0] == "settings" for call in corrupt.calls)
