"""Consolidation of labeled Parquet shards, with verification and the dataset card."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataset_task_labeler.config import LabelerConfig
from dataset_task_labeler.source import ShardInfo, sha256_file, source_root
from dataset_task_labeler.state import RunState
from dataset_task_labeler.taxonomy import RUBRICS, TASK_NAMES, TAXONOMY_VERSION, mask_to_tasks, taxonomy_fingerprint, validate_task_list


EXPORT_DIR = "export"
MANIFEST_NAME = "task_labels_manifest.json"


class ExportError(RuntimeError):
    pass


def _bits_view(array: Any) -> Any:
    import pyarrow as pa

    if pa.types.is_float64(array.type):
        return array.view(pa.int64())
    if pa.types.is_float32(array.type):
        return array.view(pa.int32())
    if pa.types.is_float16(array.type):
        return array.view(pa.int16())
    return array


def column_digest_update(digest: Any, array: Any) -> None:
    """Feed one column chunk into a digest, independently of buffer layout."""

    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    array = _bits_view(array)
    digest.update(np.asarray(array.is_valid().to_numpy(zero_copy_only=False), dtype=np.bool_).tobytes())
    kind = array.type
    if pa.types.is_string(kind) or pa.types.is_binary(kind) or pa.types.is_large_string(kind) or pa.types.is_large_binary(kind):
        filled = array.fill_null("" if pa.types.is_string(kind) or pa.types.is_large_string(kind) else b"")
        lengths = pc.binary_length(filled).to_numpy(zero_copy_only=False).astype(np.int64)
        digest.update(lengths.tobytes())
        width = np.int64 if (pa.types.is_large_string(kind) or pa.types.is_large_binary(kind)) else np.int32
        offsets = np.frombuffer(filled.buffers()[1], dtype=width, count=len(filled) + 1, offset=filled.offset * np.dtype(width).itemsize)
        data = filled.buffers()[2]
        if data is not None and len(filled):
            digest.update(memoryview(data)[int(offsets[0]) : int(offsets[-1])])
        return
    if pa.types.is_integer(kind) or pa.types.is_boolean(kind):
        digest.update(array.fill_null(0 if not pa.types.is_boolean(kind) else False).to_numpy(zero_copy_only=False).tobytes())
        return
    digest.update(json.dumps(array.to_pylist(), ensure_ascii=False, default=str).encode("utf-8"))


def _columns_equal(left: Any, right: Any) -> bool:
    return _bits_view(left.combine_chunks() if hasattr(left, "combine_chunks") else left).equals(
        _bits_view(right.combine_chunks() if hasattr(right, "combine_chunks") else right)
    )


def _hf_feature_metadata(schema: Any, column: str) -> dict[bytes, bytes]:
    metadata = dict(schema.metadata or {})
    raw = metadata.get(b"huggingface")
    if raw:
        payload = json.loads(raw)
        features = payload.setdefault("info", {}).setdefault("features", {})
        features[column] = {"feature": {"dtype": "string", "_type": "Value"}, "_type": "Sequence"}
        metadata[b"huggingface"] = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return metadata


@dataclass(frozen=True)
class ShardJob:
    work_dir: str
    config_json: str
    shard: ShardInfo
    primary_fp_id: int | None
    review_fp_id: int | None
    labeled: bool
    out_root: str
    src_root: str


def export_shard(job: ShardJob) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    config = LabelerConfig.model_validate_json(job.config_json)
    column = config.output_column
    shard = job.shard
    labels: list[list[str] | None]
    reasons: Counter[str] = Counter()
    if job.labeled:
        with RunState.open(Path(job.work_dir), read_only=True) as state:
            mapping = list(state.iter_rows(shard.shard_id))
            if len(mapping) != shard.num_rows or any(row != index for index, (row, _input) in enumerate(mapping)):
                raise ExportError(f"{shard.path}: row index is incomplete")
            if job.primary_fp_id is None or job.review_fp_id is None:
                raise ExportError("no labeling results exist for the configured models")
            # A selection pool limits labeling to its inputs; the other rows stay null.
            scope = state.scope_ids() if state.scope_size() else None
            wanted = [input_id for _row, input_id in mapping if scope is None or input_id in scope]
            decisions = state.final_decisions(job.primary_fp_id, job.review_fp_id, wanted)
        labels = []
        for _row, input_id in mapping:
            if scope is not None and input_id not in scope:
                reasons["out_of_scope"] += 1
                labels.append(None)
                continue
            decision = decisions[input_id]
            if decision.mask is None:
                reasons[decision.reason] += 1
                labels.append(None)
                continue
            reasons[decision.reason] += 1
            labels.append(mask_to_tasks(decision.mask))
        missing = {reason: count for reason, count in reasons.items() if reason.startswith(("missing", "primary_error", "review_error"))}
        if missing:
            return {"path": shard.path, "ok": False, "missing": missing}
    else:
        labels = [None] * shard.num_rows

    source = pq.ParquetFile(Path(job.src_root) / shard.path)
    if column in source.schema_arrow.names:
        raise ExportError(f"{shard.path} already has a {column!r} column")
    field = pa.field(column, pa.list_(pa.string()), nullable=True)
    schema = source.schema_arrow.append(field)
    schema = schema.with_metadata(_hf_feature_metadata(source.schema_arrow, column))
    target = Path(job.out_root) / shard.path
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    offset = 0
    added_bytes = 0
    with pq.ParquetWriter(temporary, schema, compression="snappy") as writer:
        for group in range(source.num_row_groups):
            table = source.read_row_group(group)
            values = pa.array(labels[offset : offset + table.num_rows], type=pa.list_(pa.string()))
            added_bytes += values.nbytes
            table = table.append_column(field, values)
            writer.write_table(table.replace_schema_metadata(schema.metadata), row_group_size=table.num_rows)
            offset += table.num_rows
    if offset != shard.num_rows:
        raise ExportError(f"{shard.path}: wrote {offset} rows, expected {shard.num_rows}")

    # Verification against the source, row group by row group.
    written = pq.ParquetFile(temporary)
    if written.metadata.num_rows != shard.num_rows or written.num_row_groups != source.num_row_groups:
        raise ExportError(f"{shard.path}: row count or row groups changed")
    if written.schema_arrow.names != [*source.schema_arrow.names, column]:
        raise ExportError(f"{shard.path}: column order changed")
    original_names = source.schema_arrow.names
    source_digests = {name: hashlib.sha256() for name in original_names}
    output_digests = {name: hashlib.sha256() for name in original_names}
    label_digest = hashlib.sha256()
    counts: Counter[str] = Counter()
    lengths: Counter[int] = Counter()
    empty = 0
    nulls = 0
    position = 0
    for group in range(source.num_row_groups):
        before = source.read_row_group(group)
        after = written.read_row_group(group)
        if before.num_rows != after.num_rows:
            raise ExportError(f"{shard.path}: row group {group} size changed")
        for name in original_names:
            if not _columns_equal(before.column(name), after.column(name)):
                raise ExportError(f"{shard.path}: column {name!r} differs in row group {group}")
            column_digest_update(source_digests[name], before.column(name))
            column_digest_update(output_digests[name], after.column(name))
        values = after.column(column).to_pylist()
        for value in values:
            expected = labels[position]
            position += 1
            if value != expected:
                raise ExportError(f"{shard.path}: label mismatch at row {position - 1}")
            if value is None:
                nulls += 1
                continue
            validate_task_list(value)
            lengths[len(value)] += 1
            if not value:
                empty += 1
            counts.update(value)
        label_digest.update(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if job.labeled and nulls != reasons.get("out_of_scope", 0):
        raise ExportError(f"{shard.path}: {nulls - reasons.get('out_of_scope', 0)} labeled rows are null")
    if not job.labeled and nulls != shard.num_rows:
        raise ExportError(f"{shard.path}: unlabeled split must be null")
    for name in original_names:
        if source_digests[name].hexdigest() != output_digests[name].hexdigest():
            raise ExportError(f"{shard.path}: digest of {name!r} changed")
    temporary.replace(target)
    return {
        "path": shard.path,
        "ok": True,
        "split": shard.split,
        "rows": shard.num_rows,
        "row_groups": source.num_row_groups,
        "source_sha256": shard.sha256,
        "sha256": sha256_file(target),
        "size": target.stat().st_size,
        "added_bytes": added_bytes,
        "column_sha256": {name: digest.hexdigest() for name, digest in output_digests.items()},
        "label_sha256": label_digest.hexdigest(),
        "labeled": job.labeled,
        "task_counts": dict(counts),
        "list_lengths": {str(key): value for key, value in sorted(lengths.items())},
        "empty_lists": empty,
        "null_rows": nulls,
        "out_of_scope_rows": reasons.get("out_of_scope", 0),
        "decisions": dict(reasons),
    }


def _results_version(state: RunState) -> dict[str, Any]:
    row = state.connection.execute("SELECT COUNT(*), COALESCE(MAX(updated_at), 0) FROM results").fetchone()
    return {"results": int(row[0]), "last_update": float(row[1])}


def validation_provenance(work_dir: Path, config: LabelerConfig) -> dict[str, Any]:
    """Describe a current approval without publishing local paths or annotation text."""

    fingerprints = config.fingerprints()
    for name, kind in (("decision.json", "human"), ("automatic_decision.json", "automatic")):
        path = work_dir / "pilot" / name
        try:
            decision = json.loads(path.read_text(encoding="utf-8"))
            if (
                not decision.get("passed")
                or decision.get("validation_kind", "human") != kind
                or decision.get("primary_fingerprint") != fingerprints["primary"]
                or decision.get("review_fingerprint") != fingerprints["review"]
            ):
                continue
            if kind == "automatic":
                from dataset_task_labeler.auto_evaluation import validate_auto_decision

                valid, _reason = validate_auto_decision(work_dir, config, decision)
                if not valid:
                    continue
            elif decision.get("human_validated") is False:
                continue
            chosen = decision.get("chosen")
            test = decision.get("evaluations", {}).get(chosen, {}).get("test", {})
            validation: dict[str, Any] = {
                "status": "approved",
                "validation_kind": kind,
                "human_validated": kind == "human",
                "chosen": chosen,
                "evaluated_at": decision.get("evaluated_at"),
                "targets": {
                    key: value for key, value in decision.get("targets", {}).items()
                    if key in {"macro_precision", "macro_recall", "min_coverage"}
                    and isinstance(value, (int, float))
                },
                "test": {
                    key: value for key, value in test.items()
                    if key in {
                        "documents", "macro_precision", "macro_recall", "macro_npv",
                        "conservative_macro_precision", "conservative_macro_recall",
                        "coverage", "abstentions",
                    } and (value is None or isinstance(value, (int, float)))
                },
            }
            tasks = test.get("tasks")
            if isinstance(tasks, list):
                validation["test"]["tasks"] = [
                    {
                        key: value for key, value in row.items()
                        if key in {
                            "task", "tp", "fp", "fn", "tn", "support", "precision", "recall",
                            "f1", "npv", "coverage", "abstentions", "conservative_precision",
                            "conservative_recall",
                        } and (value is None or isinstance(value, (str, int, float)))
                    }
                    for row in tasks if isinstance(row, dict) and row.get("task") in TASK_NAMES
                ]
            if kind == "automatic":
                reference = decision.get("reference", {})
                validation["reference"] = {
                    key: value for key, value in reference.items()
                    if key in {
                        "reference_sha256", "manifest_sha256", "model", "prompt_fingerprint",
                        "taxonomy_fingerprint", "sample_sha256", "cost_usd", "budget_usd",
                    } and (value is None or isinstance(value, (str, int, float)))
                }
                validation["metric_description"] = (
                    "Concordância com uma referência automática independente; "
                    "não comprova precisão ou recall perante anotadores humanos."
                )
            return validation
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            # An absent, malformed or stale decision cannot become a quality claim.
            continue
    return {"status": "unvalidated", "validation_kind": "unvalidated", "human_validated": False}


def export_dataset(
    work_dir: Path,
    config: LabelerConfig,
    *,
    workers: int = 6,
    log: Any = print,
) -> dict[str, Any]:
    """Write ``export/`` and return its manifest. Raises if anything is missing."""

    out_root = work_dir / EXPORT_DIR
    fingerprints = config.fingerprints()
    with RunState.open(work_dir) as state:
        shards = state.shards()
        if not shards:
            raise ExportError("the work directory was never prepared; run `run` first")
        primary_fp = state.find_fingerprint(fingerprints["primary"])
        review_fp = state.find_fingerprint(fingerprints["review"])
        version = _results_version(state)
        audit = state.audit_summary(review_fp) if review_fp is not None else {}
        truncated = state.truncated_inputs(review_fp) if review_fp is not None else 0
        scan = state.get_meta("scan_summary", {})
        events = state.events("worker_ready")
        scope = state.get_meta("scope") if state.scope_size() else None
    label_splits = set(config.dataset.label_splits)
    staging = out_root.with_name(EXPORT_DIR + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    jobs = [
        ShardJob(
            work_dir=str(work_dir),
            config_json=config.model_dump_json(),
            shard=shard,
            primary_fp_id=primary_fp,
            review_fp_id=review_fp,
            labeled=shard.split in label_splits,
            out_root=str(staging),
            src_root=str(source_root(config.dataset, work_dir)),
        )
        for shard in shards
    ]
    log(f"consolidando {len(jobs)} arquivos em {out_root}")
    context = multiprocessing.get_context("spawn")
    reports: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs))), mp_context=context) as pool:
        for report in pool.map(export_shard, jobs):
            reports.append(report)
    failures = [report for report in reports if not report.get("ok")]
    if failures:
        shutil.rmtree(staging, ignore_errors=True)
        missing: Counter[str] = Counter()
        for failure in failures:
            missing.update(failure.get("missing", {}))
        raise ExportError(
            "labels are incomplete: "
            + ", ".join(f"{reason}={count}" for reason, count in sorted(missing.items()))
            + "; finish `run` (and `run --retry-errors` for technical errors) before exporting"
        )
    manifest = build_manifest(config, reports, fingerprints=fingerprints, version=version, audit=audit, scan=scan, workers=events)
    manifest["coverage"]["truncated_inputs"] = truncated
    if scope is not None:
        manifest["coverage"]["scope"] = {key: scope.get(key) for key in ("kind", "size", "sha256")}
    manifest["validation"] = validation_provenance(work_dir, config)
    (staging / MANIFEST_NAME).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = render_card(config, manifest, source_root(config.dataset, work_dir) / "README.md")
    (staging / "README.md").write_text(readme, encoding="utf-8")
    if out_root.exists():
        shutil.rmtree(out_root)
    staging.replace(out_root)
    log(f"exportação verificada: {manifest['coverage']['labeled_rows']} linhas rotuladas")
    return manifest


def build_manifest(
    config: LabelerConfig,
    reports: list[dict[str, Any]],
    *,
    fingerprints: dict[str, str],
    version: dict[str, Any],
    audit: dict[str, dict[str, int]],
    scan: dict[str, Any],
    workers: list[dict[str, Any]],
) -> dict[str, Any]:
    splits: dict[str, dict[str, Any]] = {}
    totals: Counter[str] = Counter()
    lengths: Counter[str] = Counter()
    decisions: Counter[str] = Counter()
    empty = 0
    for report in sorted(reports, key=lambda item: item["path"]):
        split = splits.setdefault(report["split"], {"rows": 0, "files": 0, "bytes": 0, "added_bytes": 0, "labeled": report["labeled"]})
        split["rows"] += report["rows"]
        split["files"] += 1
        split["bytes"] += report["size"]
        split["added_bytes"] += report["added_bytes"]
        if report["labeled"]:
            split["out_of_scope_rows"] = split.get("out_of_scope_rows", 0) + report.get("out_of_scope_rows", 0)
            totals.update(report["task_counts"])
            lengths.update(report["list_lengths"])
            empty += report["empty_lists"]
            decisions.update(report["decisions"])
    labeled_rows = sum(split["rows"] - split.get("out_of_scope_rows", 0) for split in splits.values() if split["labeled"])
    out_of_scope_rows = sum(split.get("out_of_scope_rows", 0) for split in splits.values() if split["labeled"])
    return {
        "format": "dataset-task-labeler/manifest-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": {"repo_id": config.dataset.repo_id, "base_revision": config.dataset.revision},
        "column": config.output_column,
        "taxonomy": {
            "version": TAXONOMY_VERSION,
            "fingerprint": taxonomy_fingerprint(),
            "tasks": [{"number": rubric.number, "name": rubric.name, "criterion": rubric.criterion} for rubric in RUBRICS],
        },
        "models": {
            "primary": config.primary.model_dump(mode="json", exclude={"fake"}),
            "review": config.review.model_dump(mode="json", exclude={"fake"}),
        },
        "fingerprints": fingerprints,
        "results_version": version,
        "coverage": {
            "labeled_splits": list(config.dataset.label_splits),
            "labeled_rows": labeled_rows,
            "out_of_scope_rows": out_of_scope_rows,
            "unique_inputs": scan.get("inputs"),
            "duplicate_rows": scan.get("duplicate_rows"),
            "empty_lists": empty,
            "decision_sources": dict(decisions),
        },
        "distribution": {
            "task_counts": {name: int(totals.get(name, 0)) for name in TASK_NAMES},
            "task_rates": {name: (totals.get(name, 0) / labeled_rows if labeled_rows else 0.0) for name in TASK_NAMES},
            "list_lengths": dict(sorted(lengths.items(), key=lambda item: int(item[0]))),
        },
        "uncertain_after_review": {
            task: values.get("excluded_uncertain", 0) for task, values in sorted(audit.items())
        },
        "review_decisions": audit,
        "splits": splits,
        "files": [
            {
                "path": report["path"],
                "split": report["split"],
                "rows": report["rows"],
                "row_groups": report["row_groups"],
                "sha256": report["sha256"],
                "size": report["size"],
                "source_sha256": report["source_sha256"],
                "column_sha256": report["column_sha256"],
                "label_sha256": report["label_sha256"],
            }
            for report in sorted(reports, key=lambda item: item["path"])
        ],
        "replicas": workers[-8:],
    }


def _card_features(card_data: dict[str, Any], manifest: dict[str, Any], column: str) -> dict[str, Any]:
    info = card_data.get("dataset_info")
    if not isinstance(info, dict):
        return card_data
    features = [feature for feature in info.get("features", []) if feature.get("name") != column]
    features.append({"name": column, "sequence": "string"})
    info["features"] = features
    added = {name: split["added_bytes"] for name, split in manifest["splits"].items()}
    for split in info.get("splits", []):
        if split.get("name") in added and isinstance(split.get("num_bytes"), int):
            split["num_bytes"] = split["num_bytes"] + int(added[split["name"]])
    info["download_size"] = int(sum(split["bytes"] for split in manifest["splits"].values()))
    info["dataset_size"] = int(sum(split.get("num_bytes", 0) for split in info.get("splits", [])))
    return card_data


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%".replace(".", ",")


def _n(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


def _replica_layout(engine: dict[str, Any]) -> str:
    groups = engine["replicas"]
    replicas = len(groups)
    return (
        f"{replicas} {'réplica' if replicas == 1 else 'réplicas'} "
        f"(TP={len(groups[0])}; {sum(map(len, groups))} GPUs no total)"
    )


def render_card(config: LabelerConfig, manifest: dict[str, Any], source_readme: Path) -> str:
    import yaml

    header: dict[str, Any] = {}
    source_body = ""
    if source_readme.exists():
        text = source_readme.read_text(encoding="utf-8")
        source_body = text
        if text.startswith("---"):
            _, raw, source_body = text.split("---", 2)
            header = yaml.safe_load(raw) or {}
    header = _card_features(header, manifest, config.output_column)
    coverage = manifest["coverage"]
    distribution = manifest["distribution"]
    primary = manifest["models"]["primary"]
    review = manifest["models"]["review"]
    output_format = {
        "mask": "uma máscara de 25 dígitos",
        "ids": "JSON compacto de IDs",
        "named": "25 linhas com nome e decisão por tarefa",
    }[primary["output_format"]]
    lines = [
        "---",
        yaml.safe_dump(header, sort_keys=False, allow_unicode=True).rstrip(),
        "---",
        "",
        f"# {config.dataset.repo_id.split('/')[-1]} · `{config.output_column}`",
        "",
        f"Esta revisão parte de `{config.dataset.revision}` e acrescenta a coluna `{config.output_column}`: a lista, "
        "em ordem canônica e sem duplicatas, das tarefas de SFT que cada documento comporta. As colunas originais, "
        "a ordem das linhas e os splits não mudam.",
        "",
    ]
    for split_name, split in manifest["splits"].items():
        if not split["labeled"]:
            lines.append(f"- `{split_name}`: a coluna é `null` em todas as linhas.")
            continue
        labeled_rows = split["rows"] - split.get("out_of_scope_rows", 0)
        line = (
            f"- `{split_name}`: {_n(labeled_rows)} linhas rotuladas; `[]` significa que a avaliação terminou sem tarefas aplicáveis."
        )
        if coverage.get("scope"):
            line += (
                f" Só o pool de seleção ({_n(coverage['scope']['size'])} documentos escolhidos por diversidade de tema e formato) "
                f"foi avaliado: as outras {_n(split.get('out_of_scope_rows', 0))} linhas de `{split_name}` ficam `null` (não avaliadas)."
            )
        lines.append(line)
    lines += [
        "",
        f"Linhas rotuladas sem tarefas aplicáveis: {_n(coverage['empty_lists'])}.",
        "",
        "## Como foi rotulado",
        "",
        f"1. **Primeira passagem:** `{primary['model']}` (revisão `{primary.get('revision')}`), {_replica_layout(primary)}, "
        f"saída restrita a {output_format} "
        "(0 = inaplicável, 1 = aplicável, 2 = incerta), decodificação gulosa e raciocínio desativado.",
        f"2. **Revisão e contexto longo:** `{review['model']}` (revisão `{review.get('revision')}`), {_replica_layout(review)}, decide as tarefas "
        "marcadas como incertas e avalia os documentos que excedem o contexto da primeira passagem. Tarefas que "
        "continuam incertas após a revisão ficam fora da lista e são registradas para auditoria.",
        "3. Entradas idênticas do classificador (título + texto) foram avaliadas uma vez; cada reformulação foi avaliada "
        "pelo próprio texto.",
        f"4. Documentos maiores que a janela do revisor ({_n(review['max_model_len'])} tokens) foram avaliados pelo trecho "
        f"inicial que cabe, como faz o gerador com `context_truncated=true`: {_n(coverage.get('truncated_inputs', 0))} entradas.",
    ]
    validation = manifest.get("validation", {})
    kind = validation.get("validation_kind", "unvalidated")
    lines += ["", "## Avaliação da rotulação", ""]
    if kind == "automatic" and validation.get("status") == "approved":
        annotator = validation.get("reference", {}).get("model", "não informado")
        lines += [
            f"A configuração foi aprovada por avaliação automática contra uma referência de `{annotator}`, "
            "independente dos modelos de rotulação. A referência contém decisões por tarefa e evidências textuais.",
            "",
            "`human_validated=false`: as métricas medem concordância com a referência automática; "
            "não comprovam precisão ou recall perante anotadores humanos.",
        ]
        test = validation.get("test", {})
        for key, label in (
            ("coverage", "Cobertura das decisões da referência no teste"),
            ("macro_precision", "Precisão macro contra a referência, em decisões conhecidas"),
            ("macro_recall", "Recall macro contra a referência, em decisões conhecidas"),
            ("conservative_macro_precision", "Limite conservador de precisão macro, incluindo abstenções"),
            ("conservative_macro_recall", "Limite conservador de recall macro, incluindo abstenções"),
        ):
            value = test.get(key)
            if isinstance(value, (int, float)):
                lines += ["", f"- {label}: {_percent(value)}."]
    elif kind == "human" and validation.get("status") == "approved":
        lines.append("A configuração foi aprovada pela avaliação da amostra humana adjudicada (`human_validated=true`).")
    else:
        lines.append("Não há aprovação de qualidade atual vinculada a esta configuração (`human_validated=false`).")
    lines += [
        "",
        f"Taxonomia `{manifest['taxonomy']['version']}` (sha256 `{manifest['taxonomy']['fingerprint'][:16]}…`):",
        "",
        "| # | Tarefa | Critério de aplicabilidade | Linhas | Taxa |",
        "|---|---|---|---:|---:|",
    ]
    for task in manifest["taxonomy"]["tasks"]:
        count = distribution["task_counts"][task["name"]]
        lines.append(
            f"| {task['number']} | `{task['name']}` | {task['criterion']} | {_n(count)} "
            f"| {_percent(distribution['task_rates'][task['name']])} |"
        )
    lines += [
        "",
        "## Tamanho das listas",
        "",
        "| Tarefas por linha | Linhas |",
        "|---:|---:|",
    ]
    for length, count in distribution["list_lengths"].items():
        lines.append(f"| {length} | {_n(count)} |")
    uncertain = sum(manifest["uncertain_after_review"].values())
    lines += [
        "",
        f"Decisões que permaneceram incertas após a revisão e ficaram fora da lista: {_n(uncertain)}.",
        "",
        "## Uso",
        "",
        "```python",
        "from datasets import load_dataset",
        "",
        f'ds = load_dataset("{config.dataset.repo_id}", revision="{config.publish.tag}", split="train")',
        f'print(ds[0]["{config.output_column}"])',
        "```",
        "",
        f"Fixe o SHA do commit desta tag em cada execução. Os checksums de cada arquivo, os fingerprints dos modelos e "
        f"a taxonomia completa estão em `{MANIFEST_NAME}`.",
        "",
    ]
    if source_body.strip():
        lines += [
            "## Documentação da revisão de origem",
            "",
            f"O conteúdo abaixo foi preservado de `{config.dataset.repo_id}@{config.dataset.revision}`. "
            "Ele documenta a seleção, as colunas e as condições de uso da revisão de origem; "
            "eventuais próximos passos referem-se ao estado anterior à rotulação desta revisão.",
            "",
            source_body.strip(),
            "",
        ]
    return "\n".join(lines)
