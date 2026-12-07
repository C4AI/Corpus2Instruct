"""Sizing the context window from the corpus instead of the model maximum."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from corpus2instruct.config import SourceConfig
from corpus2instruct.context_profile import (
    PROMPT_OVERHEAD_TOKENS,
    cache_key,
    load_cached,
    profile_corpus,
    save_cached,
)


def _corpus(path: Path, lengths: list[int]) -> SourceConfig:
    """One document per entry, `length` repetitions of a fixed phrase."""
    phrase = "O Brasil e um pais da America do Sul. "
    path.write_text(
        "\n".join(
            json.dumps({"id": f"d-{index:04d}", "title": f"T{index}", "text": phrase * count})
            for index, count in enumerate(lengths)
        ),
        encoding="utf-8",
    )
    return SourceConfig(plugin="local", params={"path": str(path), "format": "jsonl"})


def test_head_stops_reading_once_it_has_a_sample(tmp_path: Path) -> None:
    """The property that makes this affordable on a twenty-billion-token corpus."""
    source = _corpus(tmp_path / "corpus.jsonl", [10] * 5_000)
    result = profile_corpus(source, model=None, sample_size=50, strategy="head")
    assert result.sampled == 50
    assert result.scanned <= 60  # nowhere near the 5000 documents present
    assert any("first 50" in warning for warning in result.warnings)


def test_reservoir_reads_everything_for_an_unbiased_sample(tmp_path: Path) -> None:
    source = _corpus(tmp_path / "corpus.jsonl", [10] * 500)
    result = profile_corpus(source, model=None, sample_size=50, strategy="reservoir")
    assert result.sampled == 50
    assert result.scanned == 500


def test_head_and_reservoir_disagree_on_an_ordered_corpus(tmp_path: Path) -> None:
    """Short documents first, long ones last: head never sees the tail."""
    source = _corpus(tmp_path / "corpus.jsonl", [2] * 400 + [400] * 100)
    head = profile_corpus(source, model=None, sample_size=100, strategy="head")
    reservoir = profile_corpus(source, model=None, sample_size=100, strategy="reservoir")
    assert head.percentiles["max"] < reservoir.percentiles["max"]
    assert head.recommended_context_tokens < reservoir.recommended_context_tokens


def test_recommendation_covers_the_p99_plus_the_prompt_and_the_answer(tmp_path: Path) -> None:
    source = _corpus(tmp_path / "corpus.jsonl", list(range(1, 201)))
    result = profile_corpus(source, model=None, sample_size=200, strategy="reservoir", max_output_tokens=4_096)
    assert result.recommended_context_tokens >= result.percentiles["p99"] + PROMPT_OVERHEAD_TOKENS + 4_096
    assert result.recommended_context_tokens % 1024 == 0


def test_percentiles_are_ordered(tmp_path: Path) -> None:
    source = _corpus(tmp_path / "corpus.jsonl", list(range(1, 301)))
    result = profile_corpus(source, model=None, sample_size=300, strategy="reservoir")
    values = [result.percentiles[name] for name in ("p50", "p90", "p95", "p99", "max")]
    assert values == sorted(values)


def test_a_heavy_tail_is_called_out(tmp_path: Path) -> None:
    source = _corpus(tmp_path / "corpus.jsonl", [5] * 199 + [5_000])
    result = profile_corpus(source, model=None, sample_size=200, strategy="reservoir")
    assert any("tail is heavy" in warning for warning in result.warnings)


def test_an_estimated_count_is_labelled_as_such(tmp_path: Path) -> None:
    source = _corpus(tmp_path / "corpus.jsonl", [10] * 20)
    result = profile_corpus(source, model=None, sample_size=20, strategy="head")
    assert result.counter.startswith("approximate")
    assert any("estimated, not tokenized" in warning for warning in result.warnings)


def test_empty_corpus_is_an_error(tmp_path: Path) -> None:
    source = _corpus(tmp_path / "corpus.jsonl", [])
    with pytest.raises(ValueError, match="no eligible document"):
        profile_corpus(source, model=None, sample_size=10)


def test_unknown_strategy_is_rejected(tmp_path: Path) -> None:
    source = _corpus(tmp_path / "corpus.jsonl", [10])
    with pytest.raises(ValueError, match="sampling strategy"):
        profile_corpus(source, model=None, strategy="every-other")


def test_cache_key_separates_strategies_and_sample_sizes(tmp_path: Path) -> None:
    """A cached head sample must not answer a request for a reservoir pass."""
    source = _corpus(tmp_path / "corpus.jsonl", [10])
    base = cache_key(source, None, "m", "head", 2_000)
    assert base != cache_key(source, None, "m", "reservoir", 2_000)
    assert base != cache_key(source, None, "m", "head", 500)
    assert base == cache_key(source, None, "m", "head", 2_000)


def test_profiles_round_trip_through_the_cache(tmp_path: Path) -> None:
    source = _corpus(tmp_path / "corpus.jsonl", [10] * 30)
    result = profile_corpus(source, model=None, sample_size=30, strategy="reservoir")
    key = cache_key(source, None, None, "reservoir", 30)
    save_cached(tmp_path, key, result)
    assert load_cached(tmp_path, key) == result
    assert load_cached(tmp_path, "missing") is None
