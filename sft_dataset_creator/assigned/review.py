"""Deterministic format review of an ``assigned-v1`` candidate conversation.

The reviewer receives only the candidate (payload rendered into a
conversation) and its local contract. It never reads the source document,
offsets, quotes or a judge model, and it runs no semantic regex check. A
well-formed candidate can still contain a factual error: the recorded status
expresses format conformance only.
"""

from __future__ import annotations

import json

from pydantic import ValidationError

from sft_dataset_creator.assigned.contracts import (
    REASONING_TASKS,
    TECHNICAL_MARKERS,
    FormatError,
    NumericalOperation,
    _THINK_TAG,
    compute_numerical_answer,
    compute_numerical_reasoning,
    reasoning_output_parts,
)
from sft_dataset_creator.models import EvaluationResult, SFTCandidate
from sft_dataset_creator.quality import source_reference


FORMAT_EVALUATOR = "format_review"


def format_issues(candidate: SFTCandidate) -> list[tuple[str, str | None]]:
    issues: list[tuple[str, str | None]] = []
    roles = [message.role for message in candidate.messages]
    if roles != ["system", "user", "assistant"]:
        return [("invalid_message_roles", "messages")]
    system, user, assistant = candidate.messages
    contract = candidate.metadata.get("task_contract")
    if not isinstance(contract, dict):
        return [("missing_task_contract", "metadata")]
    for message in candidate.messages:
        if not message.content.strip() or message.content != message.content.strip():
            issues.append(("blank_or_padded_message", message.role))
    expected_system = contract.get("student_system_prompt")
    if expected_system is not None and system.content != expected_system:
        issues.append(("unexpected_system_message", "system"))
    if assistant.content != candidate.output:
        issues.append(("assistant_output_mismatch", "assistant"))
    reasoning_style = contract.get("reasoning_style") or candidate.metadata.get("student_reasoning_style", "direct")
    recorded_style = candidate.metadata.get("student_reasoning_style")
    if candidate.task in REASONING_TASKS and recorded_style is not None and recorded_style != reasoning_style:
        issues.append(("reasoning_style_mismatch", "metadata"))
    expects_reasoning = candidate.task in REASONING_TASKS and reasoning_style == "think"
    for message in (system, user):
        if _THINK_TAG.search(message.content):
            issues.append(("reasoning_tags_in_conversation", message.role))
    if expects_reasoning:
        try:
            reasoning, final = reasoning_output_parts(assistant.content)
        except FormatError as exc:
            issues.append((exc.code, exc.field))
        else:
            if final != contract.get("canonical_answer"):
                issues.append(("reasoning_final_answer_mismatch", "assistant"))
            if candidate.task == "numerical_reasoning":
                try:
                    operation = NumericalOperation.model_validate(contract.get("operation"))
                    expected_answer, _instruction = compute_numerical_answer(operation)
                    expected_reasoning = compute_numerical_reasoning(operation)
                except (ValidationError, FormatError, ArithmeticError):
                    issues.append(("invalid_numerical_reasoning_contract", "metadata"))
                else:
                    if final != expected_answer:
                        issues.append(("reasoning_final_answer_mismatch", "assistant"))
                    if reasoning != expected_reasoning:
                        issues.append(("numerical_reasoning_trace_mismatch", "assistant"))
    elif _THINK_TAG.search(assistant.content):
        issues.append(("reasoning_tags_in_conversation", "assistant"))
    for message in (user, assistant):
        if TECHNICAL_MARKERS.search(message.content):
            issues.append(("technical_marker_in_conversation", message.role))
    allowed = contract.get("allowed_outputs") or []
    if allowed and assistant.content not in allowed:
        issues.append(("output_outside_allowed_labels", "assistant"))
    if contract.get("output_format") == "objeto_json":
        try:
            parsed = json.loads(assistant.content)
        except json.JSONDecodeError:
            issues.append(("assistant_json_not_parseable", "assistant"))
        else:
            if not isinstance(parsed, dict) or list(parsed) != list(contract.get("keys") or []):
                issues.append(("assistant_json_keys_mismatch", "assistant"))
    if contract.get("task") == "extractive_qa" and str(contract.get("canonical_answer")) not in user.content:
        issues.append(("extractive_span_not_in_rendered_passage", "user"))
    if not contract.get("stimulus_visible"):
        for value in contract.get("reference_values") or []:
            if source_reference(str(value)):
                issues.append(("reference_to_absent_text", "user"))
                break
    return list(dict.fromkeys(issues))


def format_review(candidate: SFTCandidate, *, duplicate: bool) -> EvaluationResult:
    """Accept or reject a candidate on format alone.

    Duplicates are reported with their own failure kind so the export
    deduplication reconciles separately from format rejections.
    """

    issues = format_issues(candidate)
    if issues:
        code, field_name = issues[0]
        return EvaluationResult(
            candidate_id=candidate.id,
            verdict="reject",
            evaluator=FORMAT_EVALUATOR,
            overall_score=0.0,
            issues=[item for item, _field in issues],
            metadata={
                "conformance": "format",
                "failure_kind": "format",
                "failure_field": field_name,
                "first_issue": code,
            },
        )
    if duplicate:
        return EvaluationResult(
            candidate_id=candidate.id,
            verdict="reject",
            evaluator=FORMAT_EVALUATOR,
            overall_score=0.0,
            issues=["duplicate_candidate"],
            metadata={"conformance": "format", "failure_kind": "duplicate"},
        )
    return EvaluationResult(
        candidate_id=candidate.id,
        verdict="accept",
        evaluator=FORMAT_EVALUATOR,
        overall_score=5.0,
        metadata={"conformance": "format"},
    )
