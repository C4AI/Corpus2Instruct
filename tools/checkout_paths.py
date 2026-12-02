#!/usr/bin/env python3
"""Diagnose, write and verify the local path map of a Corpus2Instruct checkout.

Runs, labeler work directories and pilot records keep the absolute paths of
the checkout that wrote them (for example ``/home/user/sft-dataset-creator``).
Those records feed configuration hashes, fingerprints and SHA-256 checks, so
they are never rewritten. Corpus2Instruct and dataset-task-labeler open them
through ``<checkout>/.corpus2instruct/path-map.json``, a Git-ignored file this
tool writes.

    python3 tools/checkout_paths.py            # diagnose (default, read-only)
    python3 tools/checkout_paths.py apply      # write/merge the map explicitly
    python3 tools/checkout_paths.py verify --require-old-roots-absent

``diagnose`` and ``verify`` exit 0 only when every recorded path under a known
old root resolves through the map and the environments do not depend on an
old root. The tool uses only the standard library (Python 3.8+), so it runs
before the virtualenvs are rebuilt.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import posixpath
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

MAP_FORMAT = "corpus2instruct/path-map-v1"
MAP_RELATIVE_PATH = Path(".corpus2instruct") / "path-map.json"
LEGACY_PACKAGE = "sft_dataset_creator"
LEGACY_COMMAND = "sft-dataset"
SCAN_DIRECTORIES = ("runs", "outputs", "configs", "smoke")
SCAN_SUFFIXES = (".json",)
SCAN_NAMES = ("labeler.json",)
MAX_SCAN_BYTES = 64 << 20
ABSOLUTE_PATH = re.compile(r"(?<![\w.~:/-])(/(?:[\w.@+-]+/)*[\w.@+-]+)")
PLACEHOLDERS = frozenset({"/CAMINHO/LOCAL/DO/MODELO"})
# First components that identify a recorded path as part of a checkout.
CHECKOUT_ENTRIES = (
    "runs", "outputs", "configs", "smoke", "tools", "docs", "tests", "corpus2instruct",
    ".cache", ".venv", ".venv-muse-glimmer", ".python", "data", "pyproject.toml",
)


# -- small helpers -------------------------------------------------------------


def _checkout_default() -> Path:
    return Path(__file__).resolve().parents[1]


def _map_path(checkout: Path) -> Path:
    explicit = os.environ.get("CORPUS2INSTRUCT_PATH_MAP")
    return Path(explicit).expanduser() if explicit else checkout / MAP_RELATIVE_PATH


def _norm(value: str) -> str:
    return posixpath.normpath(value)


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root + "/")


def _load_map(path: Path) -> Tuple[Dict[str, str], Optional[str]]:
    if not path.is_file():
        return {}, None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {}, f"mapa ilegível em {path}: {exc}"
    if not isinstance(payload, dict) or payload.get("format") != MAP_FORMAT or not isinstance(payload.get("mappings"), list):
        return {}, f"{path} não é um arquivo {MAP_FORMAT}"
    mappings: Dict[str, str] = {}
    for entry in payload["mappings"]:
        old, new = entry.get("from") if isinstance(entry, dict) else None, entry.get("to") if isinstance(entry, dict) else None
        if not (isinstance(old, str) and isinstance(new, str) and old.startswith("/") and new.startswith("/")):
            return {}, f"mapeamento inválido em {path}: {entry!r}"
        mappings[_norm(old)] = _norm(new)
    return mappings, None


def _map(value: str, mappings: Dict[str, str]) -> str:
    normalized = _norm(value)
    for old in sorted(mappings, key=len, reverse=True):
        if _under(normalized, old):
            return mappings[old] + normalized[len(old):]
    return value


def _iter_strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_strings(item)


def _recorded_files(checkout: Path) -> Iterator[Path]:
    for name in SCAN_DIRECTORIES:
        base = checkout / name
        if not base.is_dir():
            continue
        for directory, folders, files in os.walk(base):
            folders[:] = [folder for folder in folders if folder not in {"__pycache__", ".git"}]
            for file_name in files:
                if file_name.endswith(SCAN_SUFFIXES) or file_name.startswith(SCAN_NAMES):
                    path = Path(directory) / file_name
                    try:
                        if path.stat().st_size <= MAX_SCAN_BYTES:
                            yield path
                    except OSError:
                        continue


def _recorded_paths(path: Path) -> Iterator[Tuple[str, bool]]:
    """Absolute paths in a record: ``(path, True)`` for values that are a path,
    ``(path, False)`` for paths quoted inside free text (errors, tracebacks)."""

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return
    try:
        strings: Iterable[str] = _iter_strings(json.loads(text))
    except json.JSONDecodeError:
        strings = [text]
    for value in strings:
        if "/" not in value or value in PLACEHOLDERS:
            continue
        if value.startswith("/") and not any(character.isspace() for character in value):
            if value.count("/") >= 2:
                yield _norm(value), True
            continue
        for candidate in ABSOLUTE_PATH.findall(value):
            if candidate.count("/") >= 2 and candidate not in PLACEHOLDERS:
                yield _norm(candidate), False


def _old_root_for(recorded: str, checkout: Path) -> Optional[str]:
    """The prefix that, replaced by the checkout, makes ``recorded`` an existing checkout path."""

    parts = recorded.split("/")
    for index in range(len(parts) - 1, 1, -1):
        first = parts[index]
        if first not in CHECKOUT_ENTRIES:
            continue
        candidate = checkout.joinpath(*parts[index:])
        if candidate.exists() or candidate.is_symlink():
            prefix = "/".join(parts[:index]) or "/"
            if prefix != str(checkout) and prefix != "/":
                return prefix
    return None


# -- evidence ------------------------------------------------------------------


class Evidence:
    def __init__(self) -> None:
        self.roots: Dict[str, Counter] = defaultdict(Counter)
        self.references: Dict[str, Set[str]] = defaultdict(set)  # recorded path value -> files
        self.mentions: Dict[str, Set[str]] = defaultdict(set)  # paths quoted in free text -> files
        self.environment: List[Tuple[str, str]] = []  # (kind, detail) of environment problems
        self.notes: List[str] = []

    def root(self, prefix: str, source: str) -> None:
        self.roots[_norm(prefix)][source] += 1


def _environment_files(checkout: Path) -> Iterator[Tuple[str, Path]]:
    for venv in sorted(checkout.glob(".venv*")):
        if not (venv / "pyvenv.cfg").is_file():
            continue
        yield "pyvenv", venv / "pyvenv.cfg"
        for site in venv.glob("lib/python*/site-packages"):
            for file in site.glob("__editable__*finder.py"):
                yield "editable", file
            for file in site.glob("*.pth"):
                yield "pth", file
            for file in site.glob("*.dist-info/direct_url.json"):
                yield "direct_url", file
            for file in site.glob("*.egg-link"):
                yield "egg_link", file
        bin_dir = venv / "bin"
        if bin_dir.is_dir():
            for file in sorted(bin_dir.iterdir()):
                if file.is_file() and not file.is_symlink():
                    yield "launcher", file
                elif file.is_symlink():
                    yield "symlink", file


def _collect(checkout: Path, mappings: Dict[str, str], extra_roots: Sequence[str]) -> Evidence:
    evidence = Evidence()
    for root in extra_roots:
        evidence.root(root, "--old-root")
    for old in mappings:
        evidence.root(old, "mapa existente")
    # Symlinks next to the checkout that still point to it (the transition link).
    parent = checkout.parent
    try:
        for sibling in parent.iterdir():
            if sibling.is_symlink() and sibling.resolve() == checkout:
                evidence.root(str(sibling), "link para o checkout")
    except OSError:
        pass
    # Run artifacts.
    for file in _recorded_files(checkout):
        relative = str(file.relative_to(checkout))
        for recorded, is_value in _recorded_paths(file):
            if _under(recorded, str(checkout)):
                continue
            (evidence.references if is_value else evidence.mentions)[recorded].add(relative)
            prefix = _old_root_for(recorded, checkout)
            if prefix:
                evidence.root(prefix, "artefatos" if is_value else "texto")
    # Virtualenvs and launchers.
    for kind, file in _environment_files(checkout):
        try:
            if kind == "symlink":
                target = os.readlink(file)
                text = target if target.startswith("/") else ""
            else:
                with file.open("rb") as handle:
                    head = handle.read(4096 if kind == "launcher" else 1 << 20)
                if kind == "launcher" and not head.startswith(b"#!"):
                    continue
                text = head.decode("utf-8", "replace")
                if kind == "launcher":
                    text = text.splitlines()[0][2:].strip()
        except OSError:
            continue
        for recorded in set(ABSOLUTE_PATH.findall(text)):
            recorded = _norm(recorded)
            prefix = _old_root_for(recorded, checkout)
            if prefix:
                evidence.root(prefix, f"ambiente:{kind}")
                evidence.environment.append((kind, f"{file.relative_to(checkout)} → {recorded}"))
    return evidence


# -- reporting -----------------------------------------------------------------


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root)
    except ValueError:
        return False
    return True


def _git_ignored(checkout: Path, path: Path) -> bool:
    import subprocess

    try:
        result = subprocess.run(
            ["git", "-C", str(checkout), "check-ignore", "-q", str(path.relative_to(checkout))],
            capture_output=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return True  # without git there is nothing to commit by mistake
    return result.returncode == 0 or result.returncode == 128


def _analyse(
    checkout: Path, map_file: Path, extra_roots: Sequence[str], require_absent: bool, strict: bool = False,
) -> Dict[str, object]:
    mappings, map_error = _load_map(map_file)
    evidence = _collect(checkout, mappings, extra_roots)
    proposed = {root: str(checkout) for root in evidence.roots if root not in mappings and root != str(checkout)}
    effective = dict(mappings, **proposed)
    resolved, unresolved, foreign = 0, [], []
    for recorded, files in sorted(evidence.references.items()):
        mapped = _map(recorded, effective)
        if mapped == recorded:
            if not os.path.lexists(recorded):
                foreign.append({"path": recorded, "files": sorted(files)[:3], "count": len(files)})
            continue
        if os.path.lexists(mapped):
            resolved += 1
        else:
            unresolved.append({"path": recorded, "mapped": mapped, "files": sorted(files)[:3], "count": len(files)})
    mentions_under_old = sum(1 for recorded in evidence.mentions if _map(recorded, effective) != recorded)
    problems: List[str] = []
    if map_error:
        problems.append(map_error)
    if strict and evidence.roots and not map_file.is_file():
        problems.append(f"mapa ausente: rode `python3 tools/checkout_paths.py apply` ({map_file})")
    if strict and map_file.is_file() and _inside(map_file, checkout) and not _git_ignored(checkout, map_file):
        problems.append(f"{map_file.relative_to(checkout)} não está ignorado pelo Git")
    for old, new in mappings.items():
        if _norm(new) != str(checkout) and not _under(_norm(new), str(checkout)) and not Path(new).exists():
            problems.append(f"o mapa aponta {old} para {new}, que não existe")
    if proposed:
        problems.append("há raízes antigas sem mapeamento: " + ", ".join(sorted(proposed)))
    old_roots_present = [root for root in effective if os.path.lexists(root)]
    if require_absent and old_roots_present:
        problems.append("raízes antigas ainda existem: " + ", ".join(old_roots_present))
    if evidence.environment:
        problems.append(f"{len(evidence.environment)} arquivo(s) de ambiente ainda dependem de uma raiz antiga")
    if unresolved:
        problems.append(f"{len(unresolved)} caminho(s) registrado(s) não existem após o mapeamento")
    legacy = []
    if (checkout / LEGACY_PACKAGE).exists():
        legacy.append(f"diretório {LEGACY_PACKAGE}/ ainda existe")
    for venv in sorted(checkout.glob(".venv*")):
        if (venv / "bin" / LEGACY_COMMAND).exists():
            legacy.append(f"{venv.name}/bin/{LEGACY_COMMAND} ainda existe")
        for site in venv.glob("lib/python*/site-packages"):
            if any(site.glob(f"{LEGACY_PACKAGE.replace('_', '?')}*")) or any(site.glob("__editable__*sft_dataset_creator*")):
                legacy.append(f"{venv.name} ainda tem metadados de {LEGACY_PACKAGE}")
    for stale in ("sft_dataset_creator.egg-info", "build/lib/sft_dataset_creator"):
        if (checkout / stale).exists():
            legacy.append(f"metadado obsoleto: {stale}")
    problems.extend(legacy)
    return {
        "checkout": str(checkout),
        "map_file": str(map_file),
        "map_exists": map_file.is_file(),
        "mappings": [{"from": old, "to": new} for old, new in sorted(mappings.items())],
        "proposed": [{"from": old, "to": new, "evidence": dict(evidence.roots[old])} for old, new in sorted(proposed.items())],
        "evidence": {root: dict(counter) for root, counter in sorted(evidence.roots.items())},
        "recorded_paths": len(evidence.references),
        "resolved_through_map": resolved,
        "text_mentions_under_old_roots": mentions_under_old,
        "unresolved": unresolved,
        "foreign_unmapped": foreign,
        "environment": [detail for _kind, detail in evidence.environment],
        "old_roots_present": old_roots_present,
        "problems": problems,
        "ok": not problems,
    }


def _print(report: Dict[str, object], *, limit: int = 10) -> None:
    print(f"Checkout: {report['checkout']}")
    print(f"Mapa:     {report['map_file']} ({'existe' if report['map_exists'] else 'ausente'})")
    for entry in report["mappings"]:  # type: ignore[union-attr]
        print(f"  mapeado:  {entry['from']} → {entry['to']}")
    for entry in report["proposed"]:  # type: ignore[union-attr]
        sources = ", ".join(f"{name}={count}" for name, count in sorted(entry["evidence"].items()))
        print(f"  proposto: {entry['from']} → {entry['to']}  ({sources})")
    print(f"Caminhos absolutos registrados: {report['recorded_paths']}; resolvidos pelo mapa: {report['resolved_through_map']}")
    if report["text_mentions_under_old_roots"]:
        print(f"Menções em texto livre (erros, tracebacks) sob raízes antigas, mantidas como histórico: {report['text_mentions_under_old_roots']}")
    for entry in list(report["unresolved"])[:limit]:  # type: ignore[arg-type]
        print(f"  NÃO RESOLVIDO: {entry['path']} → {entry['mapped']}  (em {', '.join(entry['files'])})")
    foreign = list(report["foreign_unmapped"])  # type: ignore[arg-type]
    if foreign:
        print(f"Caminhos externos sem mapeamento (registros históricos de outras máquinas ou arquivos removidos): {len(foreign)}")
        for entry in foreign[:limit]:
            print(f"  {entry['path']}  (em {', '.join(entry['files'])})")
    for detail in list(report["environment"])[:limit]:  # type: ignore[arg-type]
        print(f"  ambiente: {detail}")
    if report["old_roots_present"]:
        print("Raízes antigas presentes: " + ", ".join(report["old_roots_present"]))  # type: ignore[arg-type]
    if report["problems"]:
        print("Pendências:")
        for problem in report["problems"]:  # type: ignore[union-attr]
            print(f"  - {problem}")
    else:
        print("OK: todos os caminhos registrados resolvem pelo mapa e os ambientes não dependem de raízes antigas.")


def _write_map(map_file: Path, checkout: Path, mappings: Dict[str, str]) -> None:
    payload = {
        "format": MAP_FORMAT,
        "checkout": str(checkout),
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "generator": "tools/checkout_paths.py",
        "mappings": [{"from": old, "to": new} for old, new in sorted(mappings.items())],
    }
    map_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = map_file.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, map_file)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="diagnose", choices=("diagnose", "apply", "verify"))
    parser.add_argument("--checkout", type=Path, default=None, help="raiz do checkout (padrão: a que contém esta ferramenta)")
    parser.add_argument("--old-root", action="append", default=[], help="raiz antiga a mapear explicitamente (repetível)")
    parser.add_argument("--require-old-roots-absent", action="store_true", help="falha se alguma raiz antiga ainda existir")
    parser.add_argument("--json", action="store_true", help="relatório em JSON")
    args = parser.parse_args(argv)
    checkout = (args.checkout or _checkout_default()).resolve()
    map_file = _map_path(checkout)
    extra = []
    for root in args.old_root:
        if not root.startswith("/") or _norm(root) == "/":
            parser.error(f"--old-root precisa ser absoluto: {root}")
        extra.append(_norm(root))
    strict = args.command == "verify"
    report = _analyse(checkout, map_file, extra, args.require_old_roots_absent, strict)
    if args.command == "apply":
        mappings, error = _load_map(map_file)
        if error:
            print(f"ERRO: {error}", file=sys.stderr)
            return 2
        merged = dict(mappings)
        merged.update({entry["from"]: entry["to"] for entry in report["proposed"]})  # type: ignore[union-attr]
        if merged != mappings:
            _write_map(map_file, checkout, merged)
            print(f"Mapa gravado em {map_file} com {len(merged)} mapeamento(s).")
        else:
            print(f"Mapa já atualizado em {map_file}.")
        report = _analyse(checkout, map_file, extra, args.require_old_roots_absent, strict)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print(report)
    if args.command == "apply":
        # Applying writes only the map; remaining environment work is reported, not fatal.
        blocking = [problem for problem in report["problems"] if "sem mapeamento" in problem or "ilegível" in problem]  # type: ignore[union-attr]
        return 1 if blocking else 0
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
