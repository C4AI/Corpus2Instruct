#!/usr/bin/env python3
"""Diagnose, write and verify the local path map of a Corpus2Instruct checkout.

Runs, labeler work directories and pilot records keep the absolute paths of
the checkout that wrote them (for example ``/home/user/sft-dataset-creator``).
Those records feed configuration hashes, fingerprints and SHA-256 checks, so
they are never rewritten. Corpus2Instruct and dataset-task-labeler open them
through ``<checkout>/.corpus2instruct/path-map.json``, a Git-ignored file this
tool writes.

    python3 tools/checkout_paths.py                       # diagnose: read-only, exit 0
    python3 tools/checkout_paths.py apply --old-root ROOT # map ROOT to this checkout
    python3 tools/checkout_paths.py apply --ignore-root ROOT  # record: do not map ROOT
    python3 tools/checkout_paths.py verify --require-old-roots-absent

``diagnose`` only reports: proposals, the evidence behind each one and what
is still pending (exit 0; 2 only if the tool itself fails). A root may come
from this checkout (a link to it, its virtualenvs) or only from run records,
which can also belong to another host whose runs were copied here: review
each proposal and decide explicitly with ``apply``. ``verify`` checks the
saved decisions and exits 1 while anything is pending. Standard library only
(Python 3.8+), so it runs before the virtualenvs are rebuilt.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import posixpath
import re
import subprocess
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
LOCAL_SOURCES = ("link para o checkout", "ambiente:")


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


class MapFile:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.mappings: Dict[str, str] = {}
        self.ignored: Set[str] = set()
        self.error: Optional[str] = None
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self.error = f"mapa ilegível em {path}: {exc}"
            return
        if not isinstance(payload, dict) or payload.get("format") != MAP_FORMAT or not isinstance(payload.get("mappings"), list):
            self.error = f"{path} não é um arquivo {MAP_FORMAT}"
            return
        for entry in payload["mappings"]:
            old = entry.get("from") if isinstance(entry, dict) else None
            new = entry.get("to") if isinstance(entry, dict) else None
            if not (isinstance(old, str) and isinstance(new, str) and old.startswith("/") and new.startswith("/")):
                self.error = f"mapeamento inválido em {path}: {entry!r}"
                return
            self.mappings[_norm(old)] = _norm(new)
        ignored = payload.get("ignored", [])
        if not isinstance(ignored, list) or not all(isinstance(item, str) and item.startswith("/") for item in ignored):
            self.error = f"lista 'ignored' inválida em {path}"
            return
        self.ignored = {_norm(item) for item in ignored}

    @property
    def exists(self) -> bool:
        return self.path.is_file()

    def write(self, checkout: Path) -> None:
        payload = {
            "format": MAP_FORMAT,
            "checkout": str(checkout),
            "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "generator": "tools/checkout_paths.py",
            "mappings": [{"from": old, "to": new} for old, new in sorted(self.mappings.items())],
            "ignored": sorted(self.ignored),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)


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
        if parts[index] not in CHECKOUT_ENTRIES:
            continue
        candidate = checkout.joinpath(*parts[index:])
        if candidate.exists() or candidate.is_symlink():
            prefix = "/".join(parts[:index]) or "/"
            if prefix == "/" or _under(str(checkout), prefix) or _under(prefix, str(checkout)):
                continue  # never map a parent or a child of the checkout itself
            return prefix
    return None


def _unsafe_root(root: str, checkout: Path) -> Optional[str]:
    if not root.startswith("/") or root == "/":
        return "precisa ser um caminho absoluto diferente de /"
    if _under(str(checkout), root):
        return "contém o próprio checkout"
    if _under(root, str(checkout)):
        return "fica dentro do próprio checkout"
    return None


# -- evidence ------------------------------------------------------------------


class Evidence:
    def __init__(self) -> None:
        self.roots: Dict[str, Counter] = defaultdict(Counter)
        self.samples: Dict[str, Set[str]] = defaultdict(set)
        self.references: Dict[str, Set[str]] = defaultdict(set)  # recorded path value -> files
        self.mentions: Dict[str, Set[str]] = defaultdict(set)  # paths quoted in free text -> files
        self.environment: List[Tuple[str, str, str]] = []  # (root, kind, detail)

    def root(self, prefix: str, source: str, sample: Optional[str] = None) -> None:
        prefix = _norm(prefix)
        self.roots[prefix][source] += 1
        if sample and len(self.samples[prefix]) < 5:
            self.samples[prefix].add(sample)

    def origin(self, root: str) -> str:
        sources = self.roots.get(root, Counter())
        if any(source.startswith(LOCAL_SOURCES) for source in sources):
            return "este checkout"
        if any(source in {"--old-root", "mapa existente"} for source in sources):
            return "declarada"
        return "só registros (pode ser de outro host)"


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


def _collect(checkout: Path, saved: MapFile, extra_roots: Sequence[str]) -> Evidence:
    evidence = Evidence()
    for root in extra_roots:
        evidence.root(root, "--old-root")
    for old in saved.mappings:
        evidence.root(old, "mapa existente")
    # Symlinks next to the checkout that still point to it (the transition link).
    try:
        for sibling in checkout.parent.iterdir():
            if sibling.is_symlink() and sibling.resolve() == checkout:
                evidence.root(str(sibling), "link para o checkout", sibling.name)
    except OSError:
        pass
    for file in _recorded_files(checkout):
        relative = str(file.relative_to(checkout))
        for recorded, is_value in _recorded_paths(file):
            if _under(recorded, str(checkout)):
                continue
            (evidence.references if is_value else evidence.mentions)[recorded].add(relative)
            prefix = _old_root_for(recorded, checkout)
            if prefix:
                evidence.root(prefix, "artefatos" if is_value else "texto", relative)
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
                relative = str(file.relative_to(checkout))
                evidence.root(prefix, f"ambiente:{kind}", relative)
                evidence.environment.append((prefix, kind, f"{relative} → {recorded}"))
    return evidence


# -- analysis ------------------------------------------------------------------


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root)
    except ValueError:
        return False
    return True


def _git_ignored(checkout: Path, path: Path) -> bool:
    try:
        result = subprocess.run(
            ["git", "-C", str(checkout), "check-ignore", "-q", str(path.relative_to(checkout))],
            capture_output=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return True  # without git there is nothing to commit by mistake
    return result.returncode in (0, 128)


def _resolution(evidence: Evidence, mappings: Dict[str, str]) -> Tuple[int, List[dict], List[dict]]:
    resolved, unresolved, external = 0, [], []
    for recorded, files in sorted(evidence.references.items()):
        mapped = _map(recorded, mappings)
        if mapped == recorded:
            if not os.path.lexists(recorded):
                external.append({"path": recorded, "files": sorted(files)[:3], "count": len(files)})
            continue
        if os.path.lexists(mapped):
            resolved += 1
        else:
            unresolved.append({"path": recorded, "mapped": mapped, "files": sorted(files)[:3], "count": len(files)})
    return resolved, unresolved, external


def _legacy(checkout: Path) -> List[str]:
    found = []
    if (checkout / LEGACY_PACKAGE).exists():
        found.append(f"diretório {LEGACY_PACKAGE}/ ainda existe")
    for venv in sorted(checkout.glob(".venv*")):
        if (venv / "bin" / LEGACY_COMMAND).exists():
            found.append(f"{venv.name}/bin/{LEGACY_COMMAND} ainda existe")
        for site in venv.glob("lib/python*/site-packages"):
            if any(site.glob("sft?dataset?creator*")) or any(site.glob("__editable__*sft_dataset_creator*")):
                found.append(f"{venv.name} ainda tem metadados de {LEGACY_PACKAGE}")
    for stale in ("sft_dataset_creator.egg-info", "build/lib/sft_dataset_creator"):
        if (checkout / stale).exists():
            found.append(f"metadado obsoleto: {stale}")
    return found


def _analyse(checkout: Path, saved: MapFile, extra_roots: Sequence[str], *, strict: bool, require_absent: bool) -> Dict[str, object]:
    evidence = _collect(checkout, saved, extra_roots)
    candidates = {root for root in evidence.roots if root not in saved.mappings and root not in saved.ignored}
    proposals = []
    for root in sorted(candidates):
        problem = _unsafe_root(root, checkout)
        proposals.append({
            "from": root, "to": str(checkout), "origin": evidence.origin(root),
            "evidence": dict(evidence.roots[root]), "examples": sorted(evidence.samples[root]),
            "unsafe": problem,
        })
    resolved, unresolved, _ = _resolution(evidence, saved.mappings)
    preview = dict(saved.mappings, **{item["from"]: item["to"] for item in proposals if not item["unsafe"]})
    # Paths under a proposed root are pending a decision, not external records.
    preview_resolved, preview_unresolved, external = _resolution(evidence, preview)
    mentions = sum(1 for recorded in evidence.mentions if _map(recorded, preview) != recorded)
    problems: List[str] = []
    if saved.error:
        problems.append(saved.error)
    if proposals:
        problems.append("raízes antigas sem decisão (revise e use apply --old-root ou --ignore-root): "
                        + ", ".join(item["from"] for item in proposals))
    if strict and saved.exists and _inside(saved.path, checkout) and not _git_ignored(checkout, saved.path):
        problems.append(f"{saved.path.relative_to(checkout)} não está ignorado pelo Git")
    for old, new in saved.mappings.items():
        if not Path(new).exists():
            problems.append(f"o mapa aponta {old} para {new}, que não existe")
    environment = [detail for _root, _kind, detail in evidence.environment]
    if environment:
        problems.append(f"{len(environment)} arquivo(s) de ambiente ainda dependem de uma raiz antiga")
    if unresolved:
        problems.append(f"{len(unresolved)} caminho(s) registrado(s) não existem após o mapeamento")
    present = [root for root in saved.mappings if os.path.lexists(root)]
    if require_absent and present:
        problems.append("raízes antigas ainda existem: " + ", ".join(present))
    problems.extend(_legacy(checkout))
    return {
        "checkout": str(checkout),
        "map_file": str(saved.path),
        "map_exists": saved.exists,
        "mappings": [{"from": old, "to": new} for old, new in sorted(saved.mappings.items())],
        "ignored": sorted(saved.ignored),
        "proposals": proposals,
        "recorded_paths": len(evidence.references),
        "resolved_through_map": resolved,
        "resolved_if_proposals_accepted": preview_resolved,
        "unresolved": unresolved,
        "unresolved_if_proposals_accepted": preview_unresolved,
        "external_records": external,
        "text_mentions_under_old_roots": mentions,
        "environment": environment,
        "old_roots_present": present,
        "problems": problems,
        "ok": not problems,
    }


# -- output --------------------------------------------------------------------


def _print(report: Dict[str, object], command: str, limit: int = 10) -> None:
    print(f"Checkout: {report['checkout']}")
    print(f"Mapa:     {report['map_file']} ({'existe' if report['map_exists'] else 'ausente'})")
    for entry in report["mappings"]:  # type: ignore[union-attr]
        print(f"  mapeado:  {entry['from']} → {entry['to']}")
    for root in report["ignored"]:  # type: ignore[union-attr]
        print(f"  ignorado: {root}")
    for item in report["proposals"]:  # type: ignore[union-attr]
        sources = ", ".join(f"{name}={count}" for name, count in sorted(item["evidence"].items()))
        print(f"  PROPOSTA: {item['from']} → {item['to']}  [origem: {item['origin']}]  ({sources})")
        for example in item["examples"]:
            print(f"            ex.: {example}")
        if item["unsafe"]:
            print(f"            não pode ser mapeada: {item['unsafe']}")
        else:
            print(f"            decida: apply --old-root {item['from']}   ou   apply --ignore-root {item['from']}")
    print(f"Caminhos absolutos registrados: {report['recorded_paths']}; resolvidos pelo mapa gravado: "
          f"{report['resolved_through_map']}; resolveriam aceitando as propostas: {report['resolved_if_proposals_accepted']}")
    for entry in list(report["unresolved"])[:limit]:  # type: ignore[arg-type]
        print(f"  NÃO RESOLVIDO: {entry['path']} → {entry['mapped']}  (em {', '.join(entry['files'])})")
    if report["text_mentions_under_old_roots"]:
        print(f"Menções em texto livre (erros, tracebacks) sob raízes antigas, mantidas como histórico: {report['text_mentions_under_old_roots']}")
    external = list(report["external_records"])  # type: ignore[arg-type]
    if external:
        print(f"Registros externos sem mapeamento (outras máquinas ou arquivos removidos): {len(external)}")
        for entry in external[:limit]:
            print(f"  {entry['path']}  (em {', '.join(entry['files'])})")
    for detail in list(report["environment"])[:limit]:  # type: ignore[arg-type]
        print(f"  ambiente: {detail}")
    if report["old_roots_present"]:
        print("Raízes mapeadas que ainda existem: " + ", ".join(report["old_roots_present"]))  # type: ignore[arg-type]
    if report["problems"]:
        print("Pendências:" if command == "diagnose" else "FALHAS:")
        for problem in report["problems"]:  # type: ignore[union-attr]
            print(f"  - {problem}")
    else:
        print("OK: decisões gravadas, caminhos registrados resolvem e os ambientes não dependem de raízes antigas.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="diagnose", choices=("diagnose", "apply", "verify"))
    parser.add_argument("--checkout", type=Path, default=None, help="raiz do checkout (padrão: a que contém esta ferramenta)")
    parser.add_argument("--old-root", action="append", default=[], help="apply: raiz antiga a mapear para este checkout (repetível)")
    parser.add_argument("--ignore-root", action="append", default=[], help="apply: raiz a registrar como não mapeada (repetível)")
    parser.add_argument("--require-old-roots-absent", action="store_true", help="verify: falha se alguma raiz mapeada ainda existir")
    parser.add_argument("--json", action="store_true", help="relatório em JSON")
    args = parser.parse_args(argv)
    try:
        checkout = (args.checkout or _checkout_default()).resolve()
        saved = MapFile(_map_path(checkout))
        if args.command == "apply":
            if not args.old_root and not args.ignore_root:
                report = _analyse(checkout, saved, [], strict=False, require_absent=False)
                _print(report, "diagnose")
                print("\napply exige decisões explícitas: --old-root RAIZ e/ou --ignore-root RAIZ, depois de revisar as propostas.", file=sys.stderr)
                return 1
            if saved.error:
                print(f"ERRO: {saved.error}", file=sys.stderr)
                return 2
            roots = [_norm(root) for root in args.old_root]
            ignored = [_norm(root) for root in args.ignore_root]
            for root in roots + ignored:
                problem = _unsafe_root(root, checkout)
                if problem:
                    print(f"ERRO: {root} {problem}", file=sys.stderr)
                    return 2
            conflicts = (set(roots) & set(ignored)) | (set(roots) & saved.ignored) | (set(ignored) & set(saved.mappings))
            if conflicts:
                print(f"ERRO: raiz mapeada e ignorada ao mesmo tempo: {', '.join(sorted(conflicts))}", file=sys.stderr)
                return 2
            evidence = _collect(checkout, saved, [])
            for root in roots + ignored:
                if root not in evidence.roots:
                    print(f"aviso: nenhum registro ou ambiente deste checkout cita {root}")
            saved.mappings.update({root: str(checkout) for root in roots})
            saved.ignored.update(ignored)
            saved.write(checkout)
            print(f"Mapa gravado em {saved.path}: {len(saved.mappings)} mapeamento(s), {len(saved.ignored)} ignorada(s).")
            saved = MapFile(saved.path)
        report = _analyse(checkout, saved, [], strict=args.command == "verify", require_absent=args.require_old_roots_absent)
    except Exception as exc:  # noqa: BLE001 - report tool failures distinctly
        print(f"ERRO interno: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print(report, args.command)
    if args.command == "verify":
        return 0 if report["ok"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
