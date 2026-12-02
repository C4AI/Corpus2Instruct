"""Operational resolution of paths recorded by earlier checkouts.

Run artifacts (resolved configurations, plans, manifests, labeler and pilot
records) keep the absolute paths of the checkout that wrote them. Those
records take part in configuration hashes, fingerprints and SHA-256 checks,
so they are never rewritten. Code that *opens* such a path maps it through a
local, Git-ignored file written by ``tools/checkout_paths.py``::

    <checkout>/.corpus2instruct/path-map.json
    {
      "format": "corpus2instruct/path-map-v1",
      "checkout": "/home/user/Corpus2Instruct",
      "mappings": [
        {"from": "/home/user/sft-dataset-creator", "to": "/home/user/Corpus2Instruct"}
      ]
    }

``CORPUS2INSTRUCT_PATH_MAP`` names another map file; child processes inherit
it. Only absolute paths under a mapped root change. Relative paths, model
identifiers and URLs pass through untouched, and a path is mapped once (no
chained mappings).
"""

from __future__ import annotations

import json
import os
import posixpath
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePath
from typing import Any, TypeVar

MAP_FORMAT = "corpus2instruct/path-map-v1"
MAP_RELATIVE_PATH = Path(".corpus2instruct") / "path-map.json"
MAP_ENVIRONMENT_VARIABLE = "CORPUS2INSTRUCT_PATH_MAP"

PathValue = TypeVar("PathValue", str, Path, PurePath, None)


def _normalize_root(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"path map {field} must be a non-empty string")
    normalized = posixpath.normpath(value.strip())
    if not posixpath.isabs(normalized):
        raise ValueError(f"path map {field} must be absolute: {value!r}")
    if normalized == "/":
        raise ValueError("path map cannot map the filesystem root")
    return normalized


@dataclass(frozen=True)
class PathMap:
    """Prefix mappings from old checkout roots to their current locations."""

    mappings: tuple[tuple[str, str], ...] = ()
    source: Path | None = None
    checkout: str | None = None

    @classmethod
    def from_payload(cls, payload: Any, *, source: Path | None = None) -> "PathMap":
        if not isinstance(payload, dict) or payload.get("format") != MAP_FORMAT:
            raise ValueError(f"{source or 'path map'} is not a {MAP_FORMAT} file")
        entries = payload.get("mappings")
        if not isinstance(entries, list):
            raise ValueError(f"{source or 'path map'} must list its mappings")
        pairs: dict[str, str] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("each path mapping must be an object with 'from' and 'to'")
            old = _normalize_root(entry.get("from"), "'from'")
            new = _normalize_root(entry.get("to"), "'to'")
            if old == new:
                raise ValueError(f"path mapping from {old} maps to itself")
            if pairs.get(old, new) != new:
                raise ValueError(f"path map lists {old} twice with different targets")
            pairs[old] = new
        checkout = payload.get("checkout")
        ordered = tuple(sorted(pairs.items(), key=lambda item: (-len(item[0]), item[0])))
        return cls(mappings=ordered, source=source, checkout=checkout if isinstance(checkout, str) else None)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "PathMap":
        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid path map {source}: {exc}") from exc
        return cls.from_payload(payload, source=source)

    @property
    def old_roots(self) -> tuple[str, ...]:
        return tuple(old for old, _new in self.mappings)

    def legacy_root(self, value: str | os.PathLike[str]) -> str | None:
        """The mapped old root that contains ``value``, if any."""

        text = os.fspath(value)
        if not posixpath.isabs(text):
            return None
        normalized = posixpath.normpath(text)
        for old, _new in self.mappings:
            if normalized == old or normalized.startswith(old + "/"):
                return old
        return None

    def map_text(self, value: str) -> str:
        if not posixpath.isabs(value):
            return value
        normalized = posixpath.normpath(value)
        for old, new in self.mappings:
            if normalized == old:
                return new
            if normalized.startswith(old + "/"):
                return new + normalized[len(old):]
        return value

    def resolve(self, value: PathValue) -> PathValue:
        """Map ``value`` when it lies under an old root; keep its type."""

        if value is None:
            return None
        if isinstance(value, PurePath):
            mapped = self.map_text(os.fspath(value))
            return type(value)(mapped) if mapped != os.fspath(value) else value
        if isinstance(value, str):
            return self.map_text(value) if value else value
        return value


def _package_checkout() -> Path:
    return Path(__file__).resolve().parents[1]


def find_map_file(start: str | os.PathLike[str] | None = None) -> Path | None:
    """Locate the active map file.

    Order: ``CORPUS2INSTRUCT_PATH_MAP`` (must exist when set), the checkout
    that holds this package (editable installs), then ``start`` (default: the
    working directory) and its parents.
    """

    explicit = os.environ.get(MAP_ENVIRONMENT_VARIABLE)
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"{MAP_ENVIRONMENT_VARIABLE} points to a missing file: {path}")
        return path
    candidate = _package_checkout() / MAP_RELATIVE_PATH
    if candidate.is_file():
        return candidate
    directory = Path(start or Path.cwd()).absolute()
    for folder in (directory, *directory.parents):
        candidate = folder / MAP_RELATIVE_PATH
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=1)
def active_map() -> PathMap:
    path = find_map_file()
    return PathMap.load(path) if path is not None else PathMap()


def reset_active_map() -> None:
    """Forget the cached map (after writing a new one, and in tests)."""

    active_map.cache_clear()


def resolve_path(value: PathValue) -> PathValue:
    """Map a recorded path for use; relative paths and identifiers are unchanged."""

    return active_map().resolve(value)


def resolve_model_reference(value: str | None) -> str | None:
    """Map a model or tokenizer reference only when it is an absolute local path."""

    if value is None:
        return None
    return resolve_path(str(value))


def recorded_run_dir(plan: Any) -> Path:
    """The run directory a plan was written for, after mapping old roots."""

    recorded = plan.database_path or plan.corpus_snapshot
    return Path(resolve_path(str(recorded))).parent


def run_artifact(plan: Any, recorded: str | os.PathLike[str], run_dir: str | os.PathLike[str]) -> Path:
    """Locate a file the plan recorded inside its own run directory.

    A run can be resumed from a renamed checkout or from a copy, so paths that
    pointed into the original run directory are rebased onto ``run_dir``;
    other paths only go through the map.
    """

    original = Path(resolve_path(os.fspath(recorded)))
    original_root = recorded_run_dir(plan)
    try:
        relative = original.relative_to(original_root)
    except ValueError:
        return original
    return Path(run_dir) / relative
