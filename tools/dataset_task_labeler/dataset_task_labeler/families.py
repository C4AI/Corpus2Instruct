"""Document families for the calibration/test split.

The corpus has no field linking a reformulation to its source article, so
families are approximated by overlap of proper nouns and years: rewrites of one
article keep its entities and dates even when the wording changes completely.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping


_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'’-]{2,}")
_YEAR = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2})\b")
_COMMON = {
    "the", "este", "esta", "esse", "essa", "isso", "isto", "para", "como", "com", "uma", "pelo", "pela", "entre",
    "sobre", "quando", "onde", "porque", "também", "além", "após", "durante", "segundo", "seus", "suas", "seu", "sua",
    "nos", "nas", "dos", "das", "foi", "são", "ser", "tem", "há", "mas", "não", "sim", "ele", "ela", "eles", "elas",
    "objetivo", "introdução", "conclusão", "resumo", "pergunta", "resposta", "passo", "fase", "parte", "guia",
    "contexto", "exemplo", "história", "título", "documento", "nota", "notas", "veja", "ver", "referências",
}


def signature(text: str) -> frozenset[str]:
    tokens: set[str] = set()
    for match in _WORD.finditer(text):
        word = match.group(0)
        if word[0].isupper():
            lowered = word.casefold().strip("'’-")
            if lowered not in _COMMON:
                tokens.add(lowered)
    tokens.update(f"#{year}" for year in _YEAR.findall(text))
    return frozenset(tokens)


def _jaccard(first: frozenset[str], second: frozenset[str]) -> float:
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


def group_families(documents: Mapping[str, str], *, threshold: float = 0.35, min_tokens: int = 5) -> dict[str, str]:
    """Union documents whose entity signatures overlap; returns key → family id."""

    keys = sorted(documents)
    signatures = {key: signature(documents[key]) for key in keys}
    parent = {key: key for key in keys}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for index, first in enumerate(keys):
        left = signatures[first]
        if len(left) < min_tokens:
            continue
        for second in keys[index + 1 :]:
            right = signatures[second]
            if len(right) < min_tokens:
                continue
            if _jaccard(left, right) >= threshold:
                root_a, root_b = find(first), find(second)
                if root_a != root_b:
                    parent[max(root_a, root_b)] = min(root_a, root_b)
    roots = {key: find(key) for key in keys}
    names: dict[str, str] = {}
    for key in keys:
        root = roots[key]
        names.setdefault(root, f"f{len(names) + 1:04d}")
    return {key: names[roots[key]] for key in keys}


def split_by_family(
    families: Mapping[str, str],
    *,
    calibration_fraction: float,
    seed: int,
) -> dict[str, str]:
    """Assign whole families to ``calibration`` or ``test``; returns key → split."""

    members: dict[str, list[str]] = {}
    for key, family in families.items():
        members.setdefault(family, []).append(key)
    order = sorted(members, key=lambda family: hashlib.sha256(f"{seed}:{family}".encode()).hexdigest())
    total = len(families)
    target = calibration_fraction * total
    assigned: dict[str, str] = {}
    calibration = 0
    for family in order:
        split = "calibration" if calibration + len(members[family]) / 2 <= target else "test"
        if split == "calibration":
            calibration += len(members[family])
        for key in members[family]:
            assigned[key] = split
    return assigned
