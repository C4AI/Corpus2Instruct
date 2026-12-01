"""Response contracts, parser and renderer for the ``assigned-v1`` recipe.

The generator returns a JSON envelope discriminated by ``applicable``. The
envelope never carries ``evidence``. The code, not the generator, builds the
student conversation: it permutes options, computes letters and derived
numbers, formats extraction output and appends the visible answer-format
sentence. Every check here is local to the payload and its rendered
conversation; none of them consults the source document.
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from fractions import Fraction
from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    create_model,
)

from sft_dataset_creator.assigned.catalog import (
    ACTIVE_TASKS,
    CHOICE_LETTERS,
    ENTAILMENT_LABELS,
    FACT_VERIFICATION_LABELS,
    INTENT_LABELS,
    SENTIMENT_LABELS,
    stable_int,
)
from sft_dataset_creator.quality import source_reference


class FormatError(ValueError):
    """A format violation with a stable code and the field that caused it."""

    def __init__(self, code: str, field_name: str | None = None) -> None:
        self.code = code
        self.field = field_name
        super().__init__(self.describe())

    def describe(self) -> str:
        return f"format:{self.code}" + (f"@{self.field}" if self.field else "")

    @property
    def hint(self) -> str:
        return f"{self.field}: {self.code}" if self.field else self.code


def _clean(value: str) -> str:
    if not value.strip():
        raise ValueError("blank_text")
    if value != value.strip():
        raise ValueError("outer_whitespace")
    return value


def _optional_clean(value: str) -> str:
    if value and value != value.strip():
        raise ValueError("outer_whitespace")
    return value


Text = Annotated[str, Field(min_length=1), AfterValidator(_clean)]
OptionalText = Annotated[str, AfterValidator(_optional_clean)]
Risk = Literal["low", "medium", "high"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class InapplicableResponse(Contract):
    applicable: Literal[False]
    reason: Literal["insufficient_source_support"]


class Envelope(Contract):
    applicable: Literal[True]
    risk: Risk


class OpenResponse(Envelope):
    instruction: Text
    output: Text


class DidacticResponse(Envelope):
    audience: Text
    instruction: Text
    output: Text


class SelfContainedQAResponse(Envelope):
    question: Text
    answer: Text


class PassageQAResponse(Envelope):
    passage: Text
    question: Text
    answer: Text


class ProceduralQAResponse(Envelope):
    passage: OptionalText
    question: Text
    answer: Text


class SummaryResponse(Envelope):
    passage: Text
    instruction: Text
    output: Text


class ExtractionField(Contract):
    key: Text
    value: Text


class ExtractionResponse(Envelope):
    passage: Text
    instruction: Text
    fields: Annotated[list[ExtractionField], Field(min_length=1, max_length=10)]


class ComparisonResponse(Envelope):
    passage: OptionalText
    entity_a: Text
    entity_b: Text
    axis: Text
    instruction: Text
    output: Text


class ClassificationResponse(Envelope):
    item: Text
    instruction: Text
    labels: Annotated[list[Text], Field(min_length=2, max_length=8)]
    answer: Text


class TimelineEvent(Contract):
    date: Text
    event: Text


class TimelineResponse(Envelope):
    passage: Text
    event_count: Annotated[int, Field(ge=2, le=5)]
    events: Annotated[list[TimelineEvent], Field(min_length=2, max_length=5)]


class RewriteResponse(Envelope):
    original: Text
    instruction: Text
    output: Text


class FactCheckResponse(Envelope):
    context: OptionalText
    claim: Text
    verdict: Literal["verdadeira", "falsa"]
    justification: Text


class TaxonomyCategory(Contract):
    name: Text
    items: Annotated[list[Text], Field(min_length=1, max_length=12)]


class TaxonomyResponse(Envelope):
    axis: Text
    items: Annotated[list[Text], Field(min_length=3, max_length=12)]
    categories: Annotated[list[TaxonomyCategory], Field(min_length=2, max_length=6)]


class ReasoningResponse(Envelope):
    context: OptionalText
    question: Text
    conclusion: Text
    justification: Text


class ChoiceOption(Contract):
    id: Text
    text: Text
    is_correct: bool


class ChoiceBase(Envelope):
    question: Text


class BinaryQAResponse(Envelope):
    passage: Text
    question: Text
    answer: Literal["Sim", "Não"]


class EntailmentResponse(Envelope):
    premise: Text
    hypothesis: Text
    relation: Literal["implicacao", "contradicao", "neutra"]


class SimilarityResponse(Envelope):
    sentence_1: Text
    sentence_2: Text
    score: Literal[1, 2, 3, 4, 5]


class ExtractiveQAResponse(Envelope):
    passage: Text
    question: Text
    answer: Text


class FactVerificationResponse(Envelope):
    context: Text
    claim: Text
    state: Literal["suportada", "refutada", "insuficiente"]


class SentimentBase(Envelope):
    text: Text


class IntentResponse(Envelope):
    utterance: Text
    scenario: Literal[INTENT_LABELS]  # type: ignore[valid-type]


class NumericalOperation(Contract):
    operacao: Literal["diferenca", "proporcao", "variacao_percentual"]
    valor_a: float
    valor_b: float
    unidade: OptionalText
    casas_decimais: Annotated[int, Field(ge=0, le=2)]


class NumericalResponse(Envelope):
    statement: Text
    operation: NumericalOperation


@lru_cache(maxsize=None)
def _choice_model(name: str, minimum: int, maximum: int, direction: bool) -> type[Envelope]:
    fields: dict[str, Any] = {
        "options": (
            Annotated[list[ChoiceOption], Field(min_length=minimum, max_length=maximum)],
            ...,
        ),
        "correct_option_id": (Text, ...),
    }
    if direction:
        fields = {"direction": (Literal["causa", "efeito"], ...), **fields}
    return create_model(name, __base__=ChoiceBase, **fields)


@lru_cache(maxsize=None)
def _sentiment_model(mode: str) -> type[Envelope]:
    labels = SENTIMENT_LABELS[mode]
    name = "SentimentBinaryResponse" if mode == "binaria" else "SentimentTernaryResponse"
    return create_model(name, __base__=SentimentBase, polarity=(Literal[labels], ...))


def response_model(task: str, params: dict[str, Any]) -> type[Envelope]:
    """Return the applicable envelope model for one task variant."""

    if task in {"definition", "concept_explanation"}:
        return OpenResponse
    if task == "didactic_explanation":
        return DidacticResponse
    if task == "closed_qa":
        return PassageQAResponse if params.get("passagem") == "com" else SelfContainedQAResponse
    if task == "procedural_qa":
        return ProceduralQAResponse
    if task == "summarization":
        return SummaryResponse
    if task == "information_extraction":
        return ExtractionResponse
    if task == "comparison":
        return ComparisonResponse
    if task == "classification":
        return ClassificationResponse
    if task == "timeline":
        return TimelineResponse
    if task == "rewrite":
        return RewriteResponse
    if task == "fact_checking":
        return FactCheckResponse
    if task == "taxonomy":
        return TaxonomyResponse
    if task == "reasoning":
        return ReasoningResponse
    if task == "multiple_choice_exact":
        arity = int(params["opcoes"])
        return _choice_model(f"MultipleChoice{arity}Response", arity, arity, False)
    if task == "causal_multiple_choice":
        return _choice_model("CausalMultipleChoiceResponse", 4, 4, True)
    if task == "brazilian_cultural_choice":
        return _choice_model("BrazilianCulturalChoiceResponse", 4, 5, False)
    if task == "binary_qa_exact":
        return BinaryQAResponse
    if task == "textual_entailment":
        return EntailmentResponse
    if task == "semantic_similarity":
        return SimilarityResponse
    if task == "extractive_qa":
        return ExtractiveQAResponse
    if task == "fact_verification_exact":
        return FactVerificationResponse
    if task == "sentiment_exact":
        return _sentiment_model(str(params["modo"]))
    if task == "intent_classification":
        return IntentResponse
    if task == "numerical_reasoning":
        return NumericalResponse
    raise ValueError(f"unknown assigned task: {task}")


@lru_cache(maxsize=None)
def _adapter(model: type[Envelope]) -> TypeAdapter[Any]:
    return TypeAdapter(Annotated[InapplicableResponse | model, Field(discriminator="applicable")])


def response_schema(task: str, params: dict[str, Any]) -> dict[str, Any]:
    return _adapter(response_model(task, params)).json_schema()


def _error_from_validation(exc: ValidationError) -> FormatError:
    error = exc.errors()[0]
    location = list(error.get("loc") or ())
    if location and location[0] in (0, 1, True, False, "True", "False"):
        location = location[1:]
    field_name = ".".join(str(part) for part in location) or "applicable"
    if error.get("type") == "value_error":
        code = str(error.get("msg", "")).removeprefix("Value error, ").strip() or "invalid_value"
    else:
        code = f"schema_{error.get('type', 'invalid')}"
    return FormatError(code, field_name)


def _optional_text_fields(model: type[BaseModel]) -> list[str]:
    return [
        name
        for name, info in model.model_fields.items()
        if any(getattr(item, "func", None) is _optional_clean for item in info.metadata)
    ]


def _fill_optional_text(model: type[BaseModel], payload: dict[str, Any]) -> dict[str, Any]:
    """Treat an absent optional text field as empty.

    Structured Outputs flattens the applicable/inapplicable union, so fields
    of one branch become nullable and the transport drops nulls. For the
    fields whose contract allows an empty string, absent and empty agree.
    """

    result = dict(payload)
    for name in _optional_text_fields(model):
        result.setdefault(name, "")
    for name, info in model.model_fields.items():
        nested = info.annotation
        if isinstance(nested, type) and issubclass(nested, BaseModel) and isinstance(result.get(name), dict):
            result[name] = _fill_optional_text(nested, result[name])
    return result


def parse_envelope(
    task: str,
    params: dict[str, Any],
    payload: Any,
) -> Envelope | InapplicableResponse:
    if not isinstance(payload, dict):
        raise FormatError("envelope_not_object")
    model = response_model(task, params)
    if payload.get("applicable") is True:
        payload = _fill_optional_text(model, payload)
    try:
        return _adapter(model).validate_python(payload, strict=True)
    except ValidationError as exc:
        raise _error_from_validation(exc) from exc


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKD", value)
    value = "".join(character for character in value if not unicodedata.combining(character))
    return " ".join(value.casefold().split())


def word_count(value: str) -> int:
    return len(value.split())


_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[\"“(]?[A-ZÁÀÂÃÉÊÍÓÔÕÚÜÇ0-9])")


def sentence_count(value: str) -> int:
    text = value.strip()
    if not text:
        return 0
    return len([part for part in _SENTENCE_BREAK.split(text) if part.strip()])


_THINK_TAG = re.compile(r"<\s*/?\s*think\b[^>]*>", re.IGNORECASE)
REASONING_TASKS = frozenset({"reasoning", "numerical_reasoning"})
_THINK_BLOCK = re.compile(
    r"\A<think>\n(?P<reasoning>\S(?:[\s\S]*?\S)?)\n</think>\n\n"
    r"(?P<answer>\S(?:[\s\S]*\S)?)\Z"
)


def reasoning_output_parts(output: str) -> tuple[str, str]:
    """Read exactly one non-empty reasoning block followed by a final answer."""

    if _THINK_TAG.findall(output) != ["<think>", "</think>"]:
        raise FormatError("invalid_reasoning_format", "assistant")
    match = _THINK_BLOCK.fullmatch(output)
    if match is None:
        raise FormatError("invalid_reasoning_format", "assistant")
    return match["reasoning"], match["answer"]


def _reasoning_output(reasoning: str, answer: str) -> str:
    # The renderer owns delimiters; generators supply only the explanation
    # and final answer as separate fields.
    if _THINK_TAG.search(reasoning) or _THINK_TAG.search(answer):
        raise FormatError("reasoning_tags_in_payload", "justification")
    output = f"<think>\n{reasoning}\n</think>\n\n{answer}"
    reasoning_output_parts(output)
    return output


TECHNICAL_MARKERS = re.compile(
    r"(?:\[\s*section_id\s*=|\bsource_excerpt\b|\bcontext_truncated\b|\bdocument_id\b|"
    r"\bis_correct\b|\bcorrect_option_id\b|\binsufficient_source_support\b|\"applicable\"|"
    r"\bevidence\b\s*[:=]|\((?:correta|incorreta)\)|\[(?:correta|incorreta)\]|[✓✔✗✘])",
    re.IGNORECASE,
)
_POSITION_DEPENDENT = re.compile(
    r"(?:\b(?:todas|nenhuma)\s+(?:as|das)\s+(?:alternativas\s+)?(?:anteriores|acima)\b|"
    r"\b(?:alternativas?|letras?|op[cç](?:ão|ões|ao|oes))\s+[A-E]\b|\A\s*\(?[A-E]\)\s)",
    re.IGNORECASE,
)
_YEAR = re.compile(r"(?<!\d)(\d{3,4})(?!\d)")
_NUMBER = re.compile(r"(?<![\w.,])-?\d{1,3}(?:\.\d{3})+(?:,\d+)?(?![\w])|(?<![\w.,])-?\d+(?:[.,]\d+)?(?![\w])")


@dataclass(frozen=True)
class RenderedExample:
    """Student-facing conversation content plus the local contract metadata."""

    user: str
    assistant: str
    stimulus_visible: bool
    hidden_source_texts: tuple[str, ...]
    allowed_outputs: tuple[str, ...] = ()
    canonical_answer: Any = None
    details: dict[str, Any] = field(default_factory=dict)


def _join(*blocks: str) -> str:
    return "\n\n".join(block for block in blocks if block)


def _request(*sentences: str) -> str:
    return " ".join(sentence for sentence in sentences if sentence)


def _letter_instruction(style: str) -> str:
    if style == "letra_ponto":
        return "Responda apenas com a letra da alternativa correta, seguida de ponto."
    return "Responda apenas com a letra da alternativa correta."


def _render_choices(
    task: str,
    params: dict[str, Any],
    value: Any,
    permutation_seed: int,
) -> RenderedExample:
    options: list[ChoiceOption] = list(value.options)
    ids = [option.id for option in options]
    if len(set(ids)) != len(ids):
        raise FormatError("duplicate_option_ids", "options")
    normalized = [normalize(option.text) for option in options]
    if len(set(normalized)) != len(normalized):
        raise FormatError("duplicate_options", "options")
    correct = [option for option in options if option.is_correct]
    if len(correct) != 1:
        raise FormatError("options_need_exactly_one_correct", "options")
    # The generator's own answer is checked against its marking before the
    # permutation; the letter shown to the student is computed afterwards.
    if value.correct_option_id != correct[0].id:
        raise FormatError("correct_option_id_mismatch", "correct_option_id")
    for index, option in enumerate(options):
        if _POSITION_DEPENDENT.search(option.text):
            raise FormatError("position_dependent_option", f"options.{index}.text")
    if task == "causal_multiple_choice" and value.direction != params["pergunta"]:
        raise FormatError("direction_does_not_match_request", "direction")
    order = list(range(len(options)))
    random.Random(permutation_seed).shuffle(order)
    shown = [options[index] for index in order]
    letters = CHOICE_LETTERS[: len(shown)]
    correct_index = next(index for index, option in enumerate(shown) if option.is_correct)
    letter = letters[correct_index]
    style = str(params.get("resposta", "letra"))
    lines = "\n".join(f"{label}) {option.text}" for label, option in zip(letters, shown, strict=True))
    lengths = [len(option.text) for option in options]
    correct_length = len(correct[0].text)
    return RenderedExample(
        user=_join(value.question, lines, _letter_instruction(style)),
        assistant=f"{letter}." if style == "letra_ponto" else letter,
        stimulus_visible=False,
        hidden_source_texts=(value.question, *(option.text for option in options)),
        allowed_outputs=tuple(f"{item}." if style == "letra_ponto" else item for item in letters),
        canonical_answer=correct[0].id,
        details={
            "arity": len(options),
            "answer_style": style,
            "option_order": [option.id for option in shown],
            "correct_letter": letter,
            "correct_is_longest": correct_length == max(lengths) and lengths.count(correct_length) == 1,
        },
    )


def _decimal(value: float) -> Decimal:
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise FormatError("invalid_number", "operation") from exc
    if not number.is_finite():
        raise FormatError("invalid_number", "operation")
    return number


def _statement_numbers(statement: str) -> set[Decimal]:
    values: set[Decimal] = set()
    for match in _NUMBER.finditer(statement):
        token = match.group(0)
        if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+(?:,\d+)?", token):
            token = token.replace(".", "").replace(",", ".")
        else:
            token = token.replace(",", ".")
        try:
            values.add(Decimal(token).normalize())
        except InvalidOperation:
            continue
    return values


def format_ptbr_number(value: Decimal, decimals: int) -> str:
    quantum = Decimal(1).scaleb(-decimals)
    rounded = value.quantize(quantum, rounding=ROUND_HALF_UP)
    if rounded == 0:
        rounded = abs(rounded)
    sign = "-" if rounded < 0 else ""
    integer, _, fraction = f"{abs(rounded):f}".partition(".")
    grouped = f"{int(integer):,}".replace(",", ".")
    return f"{sign}{grouped}" + (f",{fraction}" if decimals else "")


_ROUNDING_PHRASES = {
    0: "arredondado para o número inteiro mais próximo",
    1: "com uma casa decimal",
    2: "com duas casas decimais",
}


def compute_numerical_answer(operation: NumericalOperation) -> tuple[str, str]:
    """Derive the gold answer and the visible answer-format sentence in code."""

    a = _decimal(operation.valor_a)
    b = _decimal(operation.valor_b)
    decimals = operation.casas_decimais
    if operation.operacao == "diferenca":
        exact = b - a
        unit = operation.unidade
    elif operation.operacao == "proporcao":
        if b == 0:
            raise FormatError("zero_denominator", "operation.valor_b")
        exact = a / b * 100
        unit = "%"
    else:
        if a == 0:
            raise FormatError("zero_denominator", "operation.valor_a")
        exact = (b - a) / a * 100
        unit = "%"
    number = format_ptbr_number(exact, decimals)
    needs_rounding = exact != exact.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    rounding = _ROUNDING_PHRASES[decimals] if decimals or needs_rounding else ""
    if unit == "%":
        answer = f"{number}%"
        noun = "a porcentagem"
        if rounding:
            rounding = rounding.replace("arredondado", "arredondada")
    else:
        answer = f"{number} {unit}" if unit else number
        noun = "o valor e a unidade" if unit else "o número"
    instruction = f"Responda apenas com {noun}" + (f", {rounding}." if rounding else ".")
    return answer, instruction


def _plain_decimal(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", ",")


def _fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"({value.numerator}/{value.denominator})"


def compute_numerical_reasoning(operation: NumericalOperation) -> str:
    """Produce a complete, arithmetically checked explanation from the operation.

    Fractions express intermediate values exactly, including repeating
    decimals. The final answer follows the same Decimal/ROUND_HALF_UP rule
    as the canonical numerical renderer.
    """

    answer, _instruction = compute_numerical_answer(operation)
    a, b = _decimal(operation.valor_a), _decimal(operation.valor_b)
    a_text, b_text = _plain_decimal(a), _plain_decimal(b)
    a_fraction, b_fraction = Fraction(a), Fraction(b)
    if operation.operacao == "diferenca":
        result = b_fraction - a_fraction
        result_text = _fraction_text(result)
        steps = [
            f"1. Identifico o valor de referência a = {a_text} e o valor comparado b = {b_text}.",
            "2. A diferença solicitada é b − a; a ordem dos valores determina o sinal do resultado.",
            f"3. Substituindo os valores: {b_text} − ({a_text}) = {result_text}.",
            f"4. Confiro pela operação inversa: {a_text} + {result_text} = {b_text}.",
        ]
    elif operation.operacao == "proporcao":
        result = a_fraction / b_fraction * 100
        result_text = _fraction_text(result)
        steps = [
            f"1. Identifico a parte a = {a_text} e o total b = {b_text}.",
            f"2. Uso b = {b_text} como denominador. Ele é diferente de zero, portanto a divisão está definida.",
            "3. Para converter a razão em porcentagem, uso P = (a / b) × 100.",
            f"4. Substituindo: P = ({a_text} / {b_text}) × 100 = {result_text}, antes do arredondamento.",
            f"5. Confiro pela operação inversa: {b_text} × {result_text} / 100 = {a_text}.",
        ]
    else:
        difference = b_fraction - a_fraction
        difference_text = _fraction_text(difference)
        result = difference / a_fraction * 100
        result_text = _fraction_text(result)
        steps = [
            f"1. Identifico o valor inicial a = {a_text} e o valor final b = {b_text}.",
            f"2. A mudança absoluta é b − a = {b_text} − ({a_text}) = {difference_text}.",
            f"3. A base da comparação é o valor inicial a = {a_text}. Ele é diferente de zero, portanto pode ser o denominador.",
            "4. Uso a fórmula de variação percentual P = ((b − a) / a) × 100.",
            f"5. Substituindo: P = ({difference_text} / {a_text}) × 100 = {result_text}, antes do arredondamento.",
            f"6. Confiro pela operação inversa: {a_text} × (1 + {result_text} / 100) = {b_text}.",
        ]
    step = len(steps) + 1
    steps.append(
        f"{step}. Arredondo somente o resultado final para {operation.casas_decimais} "
        "casa(s) decimal(is), para o valor mais próximo: em caso de empate, "
        "o arredondamento ocorre para longe de zero."
    )
    steps.append(f"{step + 1}. Com a unidade e a precisão solicitadas, a resposta final é {answer}.")
    return "\n".join(steps)


def _check_visible_numbers(statement: str, operation: NumericalOperation) -> None:
    numbers = _statement_numbers(statement)
    for name in ("valor_a", "valor_b"):
        value = _decimal(getattr(operation, name)).normalize()
        if value not in numbers:
            raise FormatError("value_not_in_statement", f"operation.{name}")


def _rendered(
    user: str,
    assistant: str,
    *,
    visible: bool,
    hidden: tuple[str, ...] = (),
    allowed: tuple[str, ...] = (),
    canonical: Any = None,
    **details: Any,
) -> RenderedExample:
    return RenderedExample(
        user=user,
        assistant=assistant,
        stimulus_visible=visible,
        hidden_source_texts=() if visible else hidden,
        allowed_outputs=allowed,
        canonical_answer=canonical,
        details=details,
    )


def _permuted(values: list[str], seed: int) -> list[str]:
    order = list(values)
    random.Random(seed).shuffle(order)
    return order


def render_payload(
    task: str,
    params: dict[str, Any],
    value: Envelope,
    *,
    permutation_seed: int,
    reasoning_style: str = "think",
) -> RenderedExample:
    """Build the student conversation for an applicable envelope."""

    if task in {"definition", "concept_explanation"}:
        return _rendered(
            value.instruction,
            value.output,
            visible=False,
            hidden=(value.instruction, value.output),
        )
    if task == "didactic_explanation":
        if normalize(value.audience) not in normalize(value.instruction):
            raise FormatError("audience_not_named", "instruction")
        return _rendered(
            value.instruction,
            value.output,
            visible=False,
            hidden=(value.instruction, value.output),
            audience=value.audience,
        )
    if task == "closed_qa":
        if word_count(value.answer) > 30:
            raise FormatError("answer_not_short", "answer")
        passage = getattr(value, "passage", "")
        return _rendered(
            _join(passage, value.question),
            value.answer,
            visible=bool(passage),
            hidden=(value.question, value.answer),
        )
    if task == "procedural_qa":
        return _rendered(
            _join(value.passage, value.question),
            value.answer,
            visible=bool(value.passage),
            hidden=(value.question, value.answer),
        )
    if task == "summarization":
        limit = int(params.get("limite_palavras") or 0)
        if limit and word_count(value.output) > limit:
            raise FormatError("summary_exceeds_word_limit", "output")
        if word_count(value.output) >= word_count(value.passage):
            raise FormatError("summary_not_shorter_than_passage", "output")
        request = _request(
            value.instruction,
            f"Use no máximo {limit} palavras." if limit else "",
        )
        return _rendered(
            _join(value.passage, request),
            value.output,
            visible=True,
            word_limit=limit or None,
        )
    if task == "information_extraction":
        keys = [item.key for item in value.fields]
        if len({normalize(key) for key in keys}) != len(keys):
            raise FormatError("duplicate_field_keys", "fields")
        fmt = str(params["formato"])
        if fmt == "pares":
            for index, item in enumerate(value.fields):
                for name in ("key", "value"):
                    text = getattr(item, name)
                    if any(separator in text for separator in (";", "=", "\n")):
                        raise FormatError("separator_in_field", f"fields.{index}.{name}")
            output = "; ".join(f"{item.key} = {item.value}" for item in value.fields)
            format_sentence = (
                "Responda em uma linha, no formato campo = valor, com os pares separados "
                f"por ponto e vírgula, usando os campos: {', '.join(keys)}."
            )
        else:
            output = json.dumps({item.key: item.value for item in value.fields}, ensure_ascii=False)
            quoted = ", ".join(json.dumps(key, ensure_ascii=False) for key in keys)
            format_sentence = f"Responda apenas com um objeto JSON com as chaves {quoted}."
        return _rendered(
            _join(value.passage, _request(value.instruction, format_sentence)),
            output,
            visible=True,
            canonical=[[item.key, item.value] for item in value.fields],
            output_format=fmt,
            keys=keys,
        )
    if task == "comparison":
        for name in ("entity_a", "entity_b"):
            if normalize(getattr(value, name)) not in normalize(value.instruction):
                raise FormatError("entity_not_named", "instruction")
        return _rendered(
            _join(value.passage, value.instruction),
            value.output,
            visible=bool(value.passage),
            hidden=(value.instruction, value.output),
            entities=[value.entity_a, value.entity_b],
            axis=value.axis,
        )
    if task == "classification":
        labels = list(value.labels)
        if len({normalize(label) for label in labels}) != len(labels):
            raise FormatError("duplicate_labels", "labels")
        for index, label in enumerate(labels):
            if ";" in label:
                raise FormatError("separator_in_label", f"labels.{index}")
        if value.answer not in labels:
            raise FormatError("answer_not_in_labels", "answer")
        shown = _permuted(labels, permutation_seed)
        request = _request(
            value.instruction,
            f"Categorias: {'; '.join(shown)}.",
            "Responda apenas com a categoria.",
        )
        return _rendered(
            _join(value.item, request),
            value.answer,
            visible=True,
            allowed=tuple(labels),
            canonical=value.answer,
            label_order=shown,
        )
    if task == "timeline":
        if len(value.events) != value.event_count:
            raise FormatError("event_count_mismatch", "events")
        years: list[int] = []
        for event in value.events:
            match = _YEAR.search(event.date)
            if match is None:
                years = []
                break
            years.append(int(match.group(1)))
        if years and years != sorted(years):
            raise FormatError("events_not_chronological", "events")
        count = value.event_count
        request = (
            f"Organize em ordem cronológica os {count} eventos datados mencionados no texto, "
            "um por linha, no formato data — evento."
        )
        return _rendered(
            _join(value.passage, request),
            "\n".join(f"{event.date} — {event.event}" for event in value.events),
            visible=True,
            event_count=count,
        )
    if task == "rewrite":
        if normalize(value.output) == normalize(value.original):
            raise FormatError("rewrite_identical_to_original", "output")
        transformation = str(params["transformacao"])
        if transformation == "encurtar" and word_count(value.output) >= word_count(value.original):
            raise FormatError("rewrite_not_shorter", "output")
        if transformation == "duas_frases" and sentence_count(value.output) != 2:
            raise FormatError("rewrite_not_two_sentences", "output")
        return _rendered(
            _join(value.original, value.instruction),
            value.output,
            visible=True,
            transformation=transformation,
        )
    if task == "fact_checking":
        if value.verdict != params["veredito"]:
            raise FormatError("verdict_does_not_match_request", "verdict")
        label = "Verdadeira" if value.verdict == "verdadeira" else "Falsa"
        request = (
            f"Afirmação: {value.claim}\n\n"
            "A afirmação é verdadeira ou falsa? Responda com o veredito e uma justificativa curta."
        )
        return _rendered(
            _join(value.context, request),
            f"{label}. {value.justification}",
            visible=bool(value.context),
            hidden=(value.claim, value.justification),
            canonical=value.verdict,
        )
    if task == "taxonomy":
        items = list(value.items)
        if len({normalize(item) for item in items}) != len(items):
            raise FormatError("duplicate_items", "items")
        for index, item in enumerate(items):
            if "," in item or ":" in item:
                raise FormatError("separator_in_item", f"items.{index}")
        names = [category.name for category in value.categories]
        if len({normalize(name) for name in names}) != len(names):
            raise FormatError("duplicate_categories", "categories")
        for index, name in enumerate(names):
            if ":" in name or "\n" in name:
                raise FormatError("separator_in_category", f"categories.{index}.name")
        assigned = [item for category in value.categories for item in category.items]
        if sorted(assigned) != sorted(items):
            raise FormatError("items_not_assigned_exactly_once", "categories")
        shown = _permuted(items, permutation_seed)
        request = (
            f"Organize os itens a seguir por {value.axis}: {', '.join(shown)}. "
            "Responda com uma categoria por linha, no formato categoria: itens separados por vírgula."
        )
        return _rendered(
            request,
            "\n".join(f"{category.name}: {', '.join(category.items)}" for category in value.categories),
            visible=True,
            axis=value.axis,
            item_order=shown,
        )
    if task == "reasoning":
        if reasoning_style == "think":
            request = _request(
                value.question,
                "Explique passo a passo todas as etapas necessárias para chegar à conclusão, "
                "conferindo as premissas e apresentando a resposta final após o bloco de raciocínio.",
            )
            return _rendered(
                _join(value.context, request),
                _reasoning_output(value.justification, value.conclusion),
                visible=bool(value.context),
                hidden=(value.question, value.conclusion, value.justification),
                canonical=value.conclusion,
                justification_shown=True,
                reasoning_style="think",
                reasoning_expected=True,
            )
        with_justification = params.get("justificativa") == "sim"
        request = _request(value.question, "Justifique brevemente." if with_justification else "")
        output = f"{value.conclusion} {value.justification}" if with_justification else value.conclusion
        return _rendered(
            _join(value.context, request),
            output,
            visible=bool(value.context),
            hidden=(value.question, value.conclusion, value.justification),
            justification_shown=with_justification,
        )
    if task in {"multiple_choice_exact", "causal_multiple_choice", "brazilian_cultural_choice"}:
        return _render_choices(task, params, value, permutation_seed)
    if task == "binary_qa_exact":
        if value.answer != params["resposta"]:
            raise FormatError("answer_does_not_match_requested_class", "answer")
        return _rendered(
            _join(value.passage, _request(value.question, "Responda apenas com Sim ou Não.")),
            value.answer,
            visible=True,
            allowed=("Sim", "Não"),
            canonical=value.answer,
        )
    if task == "textual_entailment":
        mode = str(params["modo"])
        target = str(params["alvo"])
        if target == "nao_implicacao":
            if value.relation == "implicacao":
                raise FormatError("relation_does_not_match_request", "relation")
        elif value.relation != target:
            raise FormatError("relation_does_not_match_request", "relation")
        identical = normalize(value.premise) == normalize(value.hypothesis)
        if identical and value.relation != "implicacao":
            raise FormatError("identical_pair_requires_entailment", "relation")
        labels = ENTAILMENT_LABELS[mode]
        pair = f"Premissa: {value.premise}\nHipótese: {value.hypothesis}"
        if mode == "binaria":
            request = "A premissa implica a hipótese? Responda apenas com Sim ou Não."
        else:
            request = (
                "Classifique a relação entre a premissa e a hipótese. Responda apenas com "
                "Implicação, se a premissa garante a hipótese; Contradição, se a premissa a nega; "
                "ou Nenhuma, se a premissa não permite concluir."
            )
        return _rendered(
            _join(pair, request),
            labels[value.relation],
            visible=True,
            allowed=tuple(dict.fromkeys(labels.values())),
            canonical=value.relation,
            mode=mode,
            identical_pair=identical,
        )
    if task == "semantic_similarity":
        if value.score != int(params["nota"]):
            raise FormatError("score_does_not_match_request", "score")
        identical = normalize(value.sentence_1) == normalize(value.sentence_2)
        if identical and value.score != 5:
            raise FormatError("identical_pair_requires_score_5", "score")
        request = (
            "Avalie a similaridade de sentido entre as duas sentenças em uma escala de 1 a 5: "
            "1, sentidos sem relação; 2, mesmo tema com sentidos diferentes; 3, sentidos "
            "próximos com diferenças importantes; 4, quase equivalentes, com diferença de "
            "detalhe; 5, mesmo sentido. Responda apenas com o número."
        )
        return _rendered(
            _join(f"Sentença 1: {value.sentence_1}\nSentença 2: {value.sentence_2}", request),
            str(value.score),
            visible=True,
            allowed=("1", "2", "3", "4", "5"),
            canonical=value.score,
            identical_pair=identical,
        )
    if task == "extractive_qa":
        if value.answer not in value.passage:
            raise FormatError("answer_not_in_passage", "answer")
        request = _request(
            value.question,
            "Responda apenas com o trecho do texto que responde à pergunta, copiado literalmente.",
        )
        return _rendered(
            _join(value.passage, request),
            value.answer,
            visible=True,
            canonical=value.answer,
        )
    if task == "fact_verification_exact":
        if value.state != params["estado"]:
            raise FormatError("state_does_not_match_request", "state")
        identical = normalize(value.claim) == normalize(value.context)
        if identical and value.state != "suportada":
            raise FormatError("identical_pair_requires_supported", "state")
        profile = str(params["rotulos"])
        labels = FACT_VERIFICATION_LABELS[profile]
        pair = f"Contexto: {value.context}\nAfirmação: {value.claim}"
        if profile == "sim_nao_nenhuma":
            request = (
                "O contexto confirma a afirmação? Responda apenas com Sim, se confirma; Não, se "
                "a contradiz; ou Nenhuma, se não há informação suficiente."
            )
        else:
            request = (
                "Classifique a afirmação de acordo com o contexto. Responda apenas com "
                "Verdadeiro, Falso ou Nenhum, se o contexto não for suficiente para decidir."
            )
        return _rendered(
            _join(pair, request),
            labels[value.state],
            visible=True,
            allowed=tuple(labels.values()),
            canonical=value.state,
            label_profile=profile,
            identical_pair=identical,
        )
    if task == "sentiment_exact":
        mode = str(params["modo"])
        if mode == "binaria":
            request = (
                "A mensagem expressa avaliação positiva ou negativa? "
                "Responda apenas com positiva ou negativa."
            )
        else:
            request = (
                "Classifique a polaridade da mensagem. "
                "Responda apenas com positiva, neutra ou negativa."
            )
        return _rendered(
            _join(f"Mensagem: {value.text}", request),
            value.polarity,
            visible=True,
            allowed=SENTIMENT_LABELS[mode],
            canonical=value.polarity,
            mode=mode,
        )
    if task == "intent_classification":
        request = (
            "Em qual cenário essa solicitação se encaixa? "
            f"Opções: {'; '.join(INTENT_LABELS)}. Responda apenas com o nome do cenário."
        )
        return _rendered(
            _join(f"Solicitação: {value.utterance}", request),
            value.scenario,
            visible=True,
            allowed=INTENT_LABELS,
            canonical=value.scenario,
        )
    if task == "numerical_reasoning":
        operation = value.operation
        if operation.operacao != params["operacao"]:
            raise FormatError("operation_does_not_match_request", "operation.operacao")
        if not value.statement.endswith("?"):
            raise FormatError("statement_without_question", "statement")
        _check_visible_numbers(value.statement, operation)
        answer, instruction = compute_numerical_answer(operation)
        if answer in value.statement:
            raise FormatError("answer_in_statement", "statement")
        if reasoning_style == "think":
            final_instruction = instruction.replace("Responda apenas com", "Na resposta final, apresente apenas")
            return _rendered(
                _request(
                    value.statement,
                    "Explique passo a passo a operação, a substituição dos valores, a conferência "
                    "e o arredondamento no bloco de raciocínio.",
                    final_instruction,
                ),
                _reasoning_output(compute_numerical_reasoning(operation), answer),
                visible=True,
                canonical=answer,
                operation=operation.model_dump(mode="json"),
                reasoning_style="think",
                reasoning_expected=True,
                numerical_reasoning_source="deterministic",
            )
        return _rendered(
            _request(value.statement, instruction),
            answer,
            visible=True,
            canonical=answer,
            operation=operation.model_dump(mode="json"),
        )
    raise ValueError(f"unknown assigned task: {task}")


def check_conversation_text(rendered: RenderedExample) -> None:
    """Reject leaked fields and enforce the task's reasoning presentation."""

    for role, content in (("user", rendered.user), ("assistant", rendered.assistant)):
        if role == "assistant" and rendered.details.get("reasoning_expected"):
            _reasoning, answer = reasoning_output_parts(content)
            if answer != rendered.canonical_answer:
                raise FormatError("reasoning_final_answer_mismatch", "assistant")
        elif _THINK_TAG.search(content):
            raise FormatError("reasoning_tags_in_conversation", role)
        if TECHNICAL_MARKERS.search(content):
            raise FormatError("technical_marker_in_conversation", role)
    if rendered.stimulus_visible:
        return
    # Without a visible stimulus, a reference to "o texto" or "o trecho"
    # points to material the student never receives.
    for text in rendered.hidden_source_texts:
        if source_reference(text):
            raise FormatError("reference_to_absent_text", "user")


def render_response(
    task: str,
    params: dict[str, Any],
    payload: Any,
    *,
    seed: int,
    document_id: str,
    reasoning_style: str = "think",
) -> tuple[Envelope, RenderedExample] | InapplicableResponse:
    """Parse, check and render one payload; the permutation is stable per pair."""

    if task not in ACTIVE_TASKS:
        raise ValueError(f"unknown assigned task: {task}")
    if reasoning_style not in {"think", "direct"}:
        raise ValueError(f"unknown reasoning style: {reasoning_style}")
    value = parse_envelope(task, params, payload)
    if isinstance(value, InapplicableResponse):
        return value
    rendered = render_payload(
        task,
        params,
        value,
        permutation_seed=stable_int(seed, document_id, task, "permutation"),
        reasoning_style=reasoning_style,
    )
    check_conversation_text(rendered)
    return value, rendered
