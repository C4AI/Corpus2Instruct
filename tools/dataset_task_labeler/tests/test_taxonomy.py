from __future__ import annotations

import re

import pytest

from dataset_task_labeler.prompts import CharTokenizer, PromptRenderer, document_block, prompt_fingerprint, system_prompt
from dataset_task_labeler.taxonomy import (
    IDS_REGEX,
    MASK_REGEX,
    NAMED_REGEX,
    mask_to_named,
    parse_named,
    RUBRICS,
    TASK_NAMES,
    InvalidLabelOutput,
    mask_to_ids_json,
    mask_to_tasks,
    merge_review,
    parse_ids,
    parse_mask,
    tasks_to_mask,
    validate_task_list,
)


def test_task_names_match_the_generator_catalog() -> None:
    catalog = pytest.importorskip("sft_dataset_creator.assigned.catalog")
    assert TASK_NAMES == catalog.ACTIVE_TASKS
    # Historical tasks now hosted as variants must not reappear as labels.
    assert not set(catalog.TASK_ALIASES) & set(TASK_NAMES)
    assert [rubric.name for rubric in RUBRICS] == list(TASK_NAMES)
    assert [rubric.number for rubric in RUBRICS] == list(range(1, 26))


def test_mask_round_trip_and_canonical_names() -> None:
    chosen = ("definition", "timeline", "causal_multiple_choice")
    mask = "".join("1" if name in chosen else "0" for name in TASK_NAMES)
    assert parse_mask(mask) == mask
    assert mask_to_tasks(mask) == ["definition", "timeline", "causal_multiple_choice"]
    assert tasks_to_mask(["definition", "timeline", "causal_multiple_choice"]) == mask
    assert mask_to_tasks("0" * 25) == []


def test_uncertain_positions_stay_out_of_the_published_list() -> None:
    assert mask_to_tasks("2" + "1" + "0" * 23) == ["closed_qa"]


@pytest.mark.parametrize("value", ["0" * 24, "0" * 26, "3" + "0" * 24, "0 1" + "0" * 22, ""])
def test_invalid_masks_are_rejected(value: str) -> None:
    with pytest.raises(InvalidLabelOutput):
        parse_mask(value)


def test_ids_format_parses_into_a_mask() -> None:
    assert parse_ids('{"a":[1,7,21],"u":[25]}') == "1" + "0" * 5 + "1" + "0" * 13 + "1" + "0" * 3 + "2"
    assert parse_ids('{"a":[],"u":[]}') == "0" * 25
    # Duplicates collapse; a task both applicable and uncertain stays uncertain.
    assert parse_ids('{"a":[3,3],"u":[3]}') == "002" + "0" * 22
    with pytest.raises(InvalidLabelOutput):
        parse_ids('{"a":[26],"u":[]}')
    with pytest.raises(InvalidLabelOutput):
        parse_ids('{"a": [1], "u": []}')


def test_constrained_regexes_accept_rendered_outputs() -> None:
    mask = "0120120120120120120120120"
    assert re.fullmatch(MASK_REGEX, mask)
    assert re.fullmatch(IDS_REGEX, mask_to_ids_json(mask))
    assert parse_ids(mask_to_ids_json(mask)) == mask


def test_merge_keeps_primary_decisions_and_reports_unresolved() -> None:
    primary = "2" + "1" + "2" + "0" * 22
    review = "1" + "0" + "2" + "1" * 22
    merged, unresolved = merge_review(primary, review)
    assert merged == "1" + "1" + "2" + "0" * 22
    assert unresolved == (2,)
    assert mask_to_tasks(merged) == ["definition", "closed_qa"]


def test_validate_task_list_requires_canonical_lists() -> None:
    validate_task_list(["definition", "timeline"])
    with pytest.raises(ValueError):
        validate_task_list(["timeline", "definition"])
    with pytest.raises(ValueError):
        validate_task_list(["definition", "definition"])
    with pytest.raises(ValueError):
        validate_task_list(["unknown"])


def test_prompt_puts_every_rubric_before_the_document_in_order() -> None:
    prompt = system_prompt("mask")
    positions = [prompt.index(f"{rubric.number}. {rubric.name}:") for rubric in RUBRICS]
    assert positions == sorted(positions)
    assert prompt_fingerprint("mask") != prompt_fingerprint("ids")
    assert prompt_fingerprint("mask") == prompt_fingerprint("mask")


def test_renderer_shares_a_token_exact_prefix() -> None:
    renderer = PromptRenderer(CharTokenizer(), "mask")
    first, second = renderer.render_many([document_block("Título", "abc"), document_block(None, "outro texto")])
    prefix = renderer.prefix_ids
    assert first.token_ids[: len(prefix)] == prefix == second.token_ids[: len(prefix)]
    assert first.token_ids[-len(renderer.suffix_ids) :] == renderer.suffix_ids
    assert first.total_tokens == len(prefix) + first.document_tokens + len(renderer.suffix_ids)


def test_document_block_includes_title_only_when_present() -> None:
    assert document_block("  Báctria  ", "texto") == "Título: Báctria\n\ntexto"
    assert document_block("", "texto") == "texto"
    assert document_block(None, "texto") == "texto"


def test_named_format_round_trip_and_strict_order() -> None:
    mask = "0120120120120120120120120"
    text = mask_to_named(mask)
    assert re.fullmatch(NAMED_REGEX, text)
    assert parse_named(text) == mask
    assert text.splitlines()[0] == "definition=0" and text.splitlines()[-1] == f"{TASK_NAMES[-1]}={mask[-1]}"
    swapped = text.splitlines()
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(InvalidLabelOutput):
        parse_named("\n".join(swapped))
    with pytest.raises(InvalidLabelOutput):
        parse_named("\n".join(text.splitlines()[:-1]))
