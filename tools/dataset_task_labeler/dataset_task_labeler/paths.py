"""Operational resolution of paths recorded by earlier checkouts.

``labeler.json``, pilot records and quality-gate decisions keep the absolute
paths of the checkout that wrote them (the replicas' interpreter, the
automatic reference, the evaluated artifacts). They are evidence, so they are
never rewritten: the code that opens one maps it through the checkout's local
map, written by ``tools/checkout_paths.py``::

    <checkout>/.corpus2instruct/path-map.json
    {"format": "corpus2instruct/path-map-v1",
     "mappings": [{"from": "/old/checkout", "to": "/new/checkout"}]}

``CORPUS2INSTRUCT_PATH_MAP`` names another map file. This module uses only the
standard library, so a replica running under another interpreter (Muse
Glimmer's virtualenv) reads the same map without importing the generator.
"""

from __future__ import annotations

import json
import os
import posixpath
from functools import lru_cache
from pathlib import Path, PurePath
from typing import Any

MAP_FORMAT = "corpus2instruct/path-map-v1"
MAP_RELATIVE_PATH = Path(".corpus2instruct") / "path-map.json"
MAP_ENVIRONMENT_VARIABLE = "CORPUS2INSTRUCT_PATH_MAP"


def _root(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"path map {field} must be a non-empty string")
    normalized = posixpath.normpath(value.strip())
    if not posixpath.isabs(normalized) or normalized == "/":
        raise ValueError(f"path map {field} must be an absolute directory other than /: {value!r}")
    return normalized


def parse_mappings(payload: Any, source: str = "path map") -> tuple[tuple[str, str], ...]:
    if not isinstance(payload, dict) or payload.get("format") != MAP_FORMAT:
        raise ValueError(f"{source} is not a {MAP_FORMAT} file")
    entries = payload.get("mappings")
    if not isinstance(entries, list):
        raise ValueError(f"{source} must list its mappings")
    pairs: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each path mapping must be an object with 'from' and 'to'")
        old, new = _root(entry.get("from"), "'from'"), _root(entry.get("to"), "'to'")
        if old == new or pairs.get(old, new) != new:
            raise ValueError(f"invalid or conflicting mapping for {old}")
        pairs[old] = new
    return tuple(sorted(pairs.items(), key=lambda item: (-len(item[0]), item[0])))


def find_map_file(start: str | os.PathLike[str] | None = None) -> Path | None:
    """``CORPUS2INSTRUCT_PATH_MAP``, then the checkout holding this tool, then ``start`` and its parents."""

    explicit = os.environ.get(MAP_ENVIRONMENT_VARIABLE)
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"{MAP_ENVIRONMENT_VARIABLE} points to a missing file: {path}")
        return path
    here = Path(__file__).resolve()
    # tools/dataset_task_labeler/dataset_task_labeler/paths.py -> checkout root
    if len(here.parents) > 3:
        candidate = here.parents[3] / MAP_RELATIVE_PATH
        if candidate.is_file():
            return candidate
    directory = Path(start or Path.cwd()).absolute()
    for folder in (directory, *directory.parents):
        candidate = folder / MAP_RELATIVE_PATH
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=1)
def active_mappings() -> tuple[tuple[str, str], ...]:
    path = find_map_file()
    if path is None:
        return ()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid path map {path}: {exc}") from exc
    return parse_mappings(payload, str(path))


def reset_active_map() -> None:
    active_mappings.cache_clear()


def map_text(value: str, mappings: tuple[tuple[str, str], ...] | None = None) -> str:
    if not posixpath.isabs(value):
        return value
    normalized = posixpath.normpath(value)
    for old, new in active_mappings() if mappings is None else mappings:
        if normalized == old:
            return new
        if normalized.startswith(old + "/"):
            return new + normalized[len(old):]
    return value


def resolve_path(value: Any) -> Any:
    """Map an absolute path under an old checkout root; other values pass through unchanged."""

    if value is None:
        return None
    if isinstance(value, PurePath):
        mapped = map_text(os.fspath(value))
        return type(value)(mapped) if mapped != os.fspath(value) else value
    if isinstance(value, str) and value:
        return map_text(value)
    return value


def same_location(recorded: Any, current: Any) -> bool:
    """Whether two recorded locations name the same file once old roots are mapped."""

    if not isinstance(recorded, str) or not isinstance(current, str):
        return recorded == current
    return posixpath.normpath(map_text(recorded)) == posixpath.normpath(map_text(current))
