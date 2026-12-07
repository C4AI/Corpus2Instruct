# Measure how long the documents of a corpus actually are.
#
# The engine planner sizes the KV cache from the context it must hold. Sizing
# for the model maximum wastes most of the batch: reserving 262144 tokens for
# documents that never pass 80000 costs concurrency, and concurrency is
# throughput. This module answers "how long are they really" cheaply enough to
# run on a corpus of a few million tokens or of twenty billion.
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from corpus2instruct.config import SourceConfig
from corpus2instruct.profiles import document_is_eligible
from corpus2instruct.registry import create


# Rounded to a KV block, like the planner's windows.
_BLOCK = 1024

# Prompt scaffolding around the document: system prompt, task guidance, JSON
# envelope and chat template. Measured across the built-in tasks, the largest
# is well under this.
PROMPT_OVERHEAD_TOKENS = 2_048

PERCENTILES = (50, 90, 95, 99, 100)


@dataclass(frozen=True)
class ContextProfile:
    """Document length distribution and the window it implies."""

    scanned: int
    sampled: int
    strategy: str
    counter: str
    percentiles: dict[str, int]
    recommended_context_tokens: int
    max_output_tokens: int
    truncated_above_recommended: float
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile(ordered: list[int], fraction: float) -> int:
    if not ordered:
        return 0
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return int(ordered[index])


def _approximate_tokens(text: str) -> int:
    # Portuguese with diacritics runs near 3.2 characters per token on the
    # common tokenizers; 4.0 would under-count and undersize the window.
    return max(1, math.ceil(len(text) / 3.2))


def resolve_counter(model: str | None, cache_dir: Path | None) -> tuple[Callable[[str], int], str]:
    """The model's own tokenizer when it can be loaded, else an estimate."""
    if not model:
        return _approximate_tokens, "approximate"
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return _approximate_tokens, "approximate (transformers not installed)"
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model, cache_dir=str(cache_dir) if cache_dir else None
        )
    except Exception:  # noqa: BLE001 - offline, gated or missing checkpoint
        return _approximate_tokens, f"approximate ({model} tokenizer unavailable)"
    return (lambda text: len(tokenizer.encode(text, add_special_tokens=False))), f"tokenizer:{model}"


def _document_text(document: Any) -> str:
    sections = document.evidence_sections()
    if sections:
        # Mirror how a request renders the document, headers included.
        return "\n\n".join(f"[section_id={item.id}]\n{item.text}" for item in sections)
    return document.text


def _iter_lengths(
    source_config: SourceConfig,
    *,
    profile: str | None,
    counter: Callable[[str], int],
    sample_size: int,
    strategy: str,
    seed: int,
    progress: Callable[[int, int], None] | None,
    progress_every: int,
) -> tuple[list[int], int]:
    """Collect token lengths, returning (sample, documents scanned)."""
    source = create("sources", source_config.plugin, source_config)
    rng = random.Random(seed)
    sample: list[int] = []
    scanned = 0
    eligible = 0
    for document in source.iter_documents():
        scanned += 1
        if progress is not None and progress_every and scanned % progress_every == 0:
            progress(scanned, len(sample))
        if not document_is_eligible(document, profile):
            continue
        eligible += 1
        length = counter(_document_text(document))
        if len(sample) < sample_size:
            sample.append(length)
        elif strategy == "reservoir":
            # Unbiased over a stream of unknown length, at the cost of reading
            # all of it. For a 20B-token corpus that is one long pass.
            position = rng.randrange(eligible)
            if position < sample_size:
                sample[position] = length
        else:
            # "head" stops as soon as it has enough, which is what makes this
            # usable on corpora too large to read through.
            break
    return sample, scanned


def profile_corpus(  # noqa: PLR0913
    source_config: SourceConfig,
    *,
    profile: str | None = None,
    model: str | None = None,
    cache_dir: Path | None = None,
    sample_size: int = 2_000,
    strategy: str = "head",
    seed: int = 42,
    max_output_tokens: int = 4_096,
    progress: Callable[[int, int], None] | None = None,
    progress_every: int = 50_000,
) -> ContextProfile:
    """Sample the corpus and recommend a context window.

    ``head`` reads only until it has a sample, so it costs the same on a corpus
    of ten thousand documents and one of forty million; it is biased when the
    corpus is ordered by anything correlated with length. ``reservoir`` removes
    that bias and costs one full pass.
    """
    if sample_size < 1:
        raise ValueError("sample_size must be at least one")
    if strategy not in {"head", "reservoir"}:
        raise ValueError(f"unknown sampling strategy: {strategy!r}")

    counter, counter_name = resolve_counter(model, cache_dir)
    sample, scanned = _iter_lengths(
        source_config,
        profile=profile,
        counter=counter,
        sample_size=sample_size,
        strategy=strategy,
        seed=seed,
        progress=progress,
        progress_every=progress_every,
    )
    if not sample:
        raise ValueError("no eligible document was found; check --profile and the field mapping")

    ordered = sorted(sample)
    percentiles = {f"p{value}": _percentile(ordered, value / 100) for value in PERCENTILES}
    percentiles["max"] = percentiles.pop("p100")

    target = percentiles["p99"] + PROMPT_OVERHEAD_TOKENS + max_output_tokens
    recommended = int(math.ceil(target / _BLOCK) * _BLOCK)
    above = sum(1 for length in ordered if length > percentiles["p99"]) / len(ordered)

    warnings: list[str] = []
    if counter_name.startswith("approximate"):
        warnings.append(
            f"lengths are estimated, not tokenized ({counter_name}); treat the window as approximate"
        )
    if strategy == "head":
        warnings.append(
            f"sampled the first {len(sample)} eligible documents; if the corpus is ordered by "
            "length, source or date, rerun with --strategy reservoir for an unbiased sample"
        )
    if len(sample) < sample_size:
        warnings.append(f"corpus yielded only {len(sample)} eligible documents, fewer than the requested sample")
    if percentiles["max"] > percentiles["p99"] * 4:
        warnings.append(
            f"the longest document sampled is {percentiles['max']:,} tokens against a p99 of "
            f"{percentiles['p99']:,}; the tail is heavy and those documents will be truncated"
        )

    return ContextProfile(
        scanned=scanned,
        sampled=len(sample),
        strategy=strategy,
        counter=counter_name,
        percentiles=percentiles,
        recommended_context_tokens=recommended,
        max_output_tokens=max_output_tokens,
        truncated_above_recommended=round(above, 4),
        warnings=warnings,
    )


def cache_key(  # noqa: PLR0913
    source_config: SourceConfig,
    profile: str | None,
    model: str | None,
    strategy: str = "head",
    sample_size: int = 2_000,
    max_output_tokens: int = 4_096,
) -> str:
    """Identify a profile by everything that changes its answer.

    Strategy and sample size belong in the key: a cached head sample must not
    be returned to someone who asked for an unbiased reservoir pass.
    """
    payload = json.dumps(
        {
            "source": source_config.model_dump(mode="json"),
            "profile": profile,
            "model": model,
            "strategy": strategy,
            "sample_size": sample_size,
            "max_output_tokens": max_output_tokens,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_cached(cache_dir: Path, key: str) -> ContextProfile | None:
    path = Path(cache_dir) / "context-profiles" / f"{key}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    try:
        return ContextProfile(**payload)
    except TypeError:
        return None


def save_cached(cache_dir: Path, key: str, profile: ContextProfile) -> Path:
    path = Path(cache_dir) / "context-profiles" / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile.as_dict(), indent=2), encoding="utf-8")
    return path


__all__ = [
    "PROMPT_OVERHEAD_TOKENS",
    "ContextProfile",
    "cache_key",
    "load_cached",
    "profile_corpus",
    "resolve_counter",
    "save_cached",
]
