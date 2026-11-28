from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Generic, Literal, TypeVar

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from sft_dataset_creator.models import Document, SFTCandidate
from sft_dataset_creator.quality import candidate_source_reference


CANONICAL_TASK_NAMES = (
    "definition",
    "closed_qa",
    "summarization",
    "information_extraction",
    "comparison",
    "classification",
    "timeline",
    "rewrite",
    "concept_explanation",
    "structured_extraction",
    "fact_checking",
    "taxonomy",
    "short_answer",
    "didactic_explanation",
    "reasoning",
    "multiple_choice_exact",
    "binary_qa_exact",
    "textual_entailment",
    "semantic_similarity",
    "extractive_qa",
    "causal_multiple_choice",
    "brazilian_cultural_choice",
    "fact_verification_exact",
    "sentiment_exact",
    "intent_classification",
)


LEGACY_TASK_NAMES = CANONICAL_TASK_NAMES[:15]
EXACT_TASK_NAMES = CANONICAL_TASK_NAMES[15:]

INTENT_LABELS = (
    "geral",
    "data/hora",
    "recomendação",
    "entrega",
    "áudio",
    "calendário",
    "transporte",
    "listas",
    "clima",
    "IoT",
    "tocar/jogar",
    "culinária",
    "social",
    "email",
    "perguntas e respostas",
    "alarme",
    "notícias",
    "música",
)

EXACT_OUTPUTS: dict[str, tuple[str, ...]] = {
    "multiple_choice_exact": ("A", "B", "C", "D"),
    "binary_qa_exact": ("Sim", "Não"),
    "textual_entailment": ("Implicação", "Contradição", "Nenhuma"),
    "semantic_similarity": ("1", "2", "3", "4", "5"),
    "extractive_qa": (),
    "causal_multiple_choice": ("A", "B", "C", "D"),
    "brazilian_cultural_choice": ("A", "B", "C", "D", "E"),
    "fact_verification_exact": ("Verdadeiro", "Falso", "Nenhum"),
    "sentiment_exact": ("positiva", "neutra", "negativa"),
    "intent_classification": INTENT_LABELS,
}


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class InapplicableTaskResult(ContractModel):
    """Terminal result returned when a document cannot support a task."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    reason: Literal["insufficient_source_support"]


class InapplicableResponse(ContractModel):
    applicable: Literal[False]
    reason: Literal["insufficient_source_support"]


class EvidencePayload(ContractModel):
    section_id: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    quote: str = Field(min_length=1)

    @model_validator(mode="after")
    def valid_offsets_and_quote(self) -> "EvidencePayload":
        if self.end <= self.start:
            raise ValueError("evidence_end_must_exceed_start")
        if not self.quote.strip():
            raise ValueError("empty_evidence_quote")
        return self


Risk = Literal["low", "medium", "high"]


class ApplicableBase(ContractModel):
    applicable: Literal[True]
    system: str = Field(min_length=1)
    risk: Risk

    @model_validator(mode="after")
    def nonblank_system(self) -> "ApplicableBase":
        if not self.system.strip():
            raise ValueError("empty_system")
        if self.system != self.system.strip():
            raise ValueError("system_has_outer_whitespace")
        return self


class GenericResponse(ApplicableBase):
    instruction: str = Field(min_length=1)
    input: str
    output: str = Field(min_length=1)

    @model_validator(mode="after")
    def nonblank_user_facing_fields(self) -> "GenericResponse":
        if not self.instruction.strip() or not self.output.strip():
            raise ValueError("empty_instruction_or_output")
        if self.instruction != self.instruction.strip():
            raise ValueError("instruction_has_outer_whitespace")
        if self.input != self.input.strip():
            raise ValueError("input_has_outer_whitespace")
        if self.output != self.output.strip():
            raise ValueError("output_has_outer_whitespace")
        return self


class GenericApplicableResponse(GenericResponse):
    evidence: list[EvidencePayload] = Field(min_length=1)


ReasoningOutput = Annotated[
    str, Field(min_length=1, pattern=r"^<think>\n[\s\S]+\n</think>\n\n[\s\S]+$")
]


class ReasoningResponse(GenericResponse):
    output: ReasoningOutput


class ReasoningApplicableResponse(GenericApplicableResponse):
    output: ReasoningOutput


ChoiceLabel = Literal["A", "B", "C", "D", "E"]


class Choice(ContractModel):
    label: ChoiceLabel
    text: str = Field(min_length=1)
    is_correct: bool

    @model_validator(mode="after")
    def nonblank_text(self) -> "Choice":
        if not self.text.strip():
            raise ValueError("empty_choice")
        if self.text != self.text.strip():
            raise ValueError("choice_has_outer_whitespace")
        return self


class ChoicePayload(Choice):
    evidence: list[EvidencePayload] = Field(min_length=1)


def _validate_choices(
    choices: Sequence[Choice],
    labels: tuple[str, ...],
    answer: str,
) -> None:
    if tuple(choice.label for choice in choices) != labels:
        raise ValueError("invalid_choice_labels")
    normalized = [_normalize(choice.text) for choice in choices]
    if len(set(normalized)) != len(normalized):
        raise ValueError("duplicate_choices")
    correct = [choice.label for choice in choices if choice.is_correct]
    if correct != [answer]:
        raise ValueError("answer_does_not_match_unique_correct_choice")


def _require_clean_text(field_name: str, value: str) -> None:
    if not value.strip():
        raise ValueError(f"empty_{field_name}")
    if value != value.strip():
        raise ValueError(f"{field_name}_has_outer_whitespace")


def _validate_stimulus(value: str) -> str:
    _require_clean_text("stimulus", value)
    return value


VisibleText = Annotated[str, Field(min_length=1), AfterValidator(_validate_stimulus)]
Stimulus = TypeVar("Stimulus", str, EvidencePayload)
Option = TypeVar("Option", bound=Choice)


class MultipleChoiceResponse(ApplicableBase, Generic[Option]):
    question: str = Field(min_length=1)
    choices: list[Option] = Field(min_length=4, max_length=4)
    answer: Literal["A", "B", "C", "D"]

    @model_validator(mode="after")
    def valid_choices(self) -> "MultipleChoiceResponse[Option]":
        _require_clean_text("question", self.question)
        _validate_choices(self.choices, ("A", "B", "C", "D"), self.answer)
        return self


class MultipleChoiceApplicableResponse(MultipleChoiceResponse[ChoicePayload]):
    pass


class BinaryQAResponse(ApplicableBase, Generic[Stimulus]):
    passage: Stimulus
    question: str = Field(min_length=1)
    answer: Literal["Sim", "Não"]

    @model_validator(mode="after")
    def valid_question(self) -> "BinaryQAResponse[Stimulus]":
        _require_clean_text("question", self.question)
        return self


class BinaryQAApplicableResponse(BinaryQAResponse[EvidencePayload]):
    pass


class VisibleBinaryQAResponse(BinaryQAResponse[str]):
    passage: VisibleText


class TextualEntailmentResponse(ApplicableBase, Generic[Stimulus]):
    premise: Stimulus
    hypothesis: str = Field(min_length=1)
    answer: Literal["Implicação", "Contradição", "Nenhuma"]

    @model_validator(mode="after")
    def valid_hypothesis(self) -> "TextualEntailmentResponse[Stimulus]":
        _require_clean_text("hypothesis", self.hypothesis)
        return self


class TextualEntailmentApplicableResponse(TextualEntailmentResponse[EvidencePayload]):
    evidence: list[EvidencePayload] = Field(min_length=1)


class VisibleTextualEntailmentResponse(TextualEntailmentResponse[str]):
    premise: VisibleText


class SemanticSimilarityResponse(ApplicableBase):
    sentence_1: str = Field(min_length=1)
    sentence_2: str = Field(min_length=1)
    answer: Literal["1", "2", "3", "4", "5"]

    @model_validator(mode="after")
    def valid_sentences(self) -> "SemanticSimilarityResponse":
        _require_clean_text("sentence_1", self.sentence_1)
        _require_clean_text("sentence_2", self.sentence_2)
        return self


class SemanticSimilarityApplicableResponse(SemanticSimilarityResponse):
    sentence_1_evidence: list[EvidencePayload] = Field(min_length=1)
    sentence_2_evidence: list[EvidencePayload] = Field(min_length=1)


class ExtractiveQAResponse(ApplicableBase, Generic[Stimulus]):
    passage: Stimulus
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)

    @model_validator(mode="after")
    def literal_nonblank_answer(self) -> "ExtractiveQAResponse[Stimulus]":
        _require_clean_text("question", self.question)
        if self.answer != self.answer.strip():
            raise ValueError("extractive_answer_has_outer_whitespace")
        passage = self.passage.quote if isinstance(self.passage, EvidencePayload) else self.passage
        if self.answer not in passage:
            raise ValueError("extractive_answer_not_in_passage")
        return self


class ExtractiveQAApplicableResponse(ExtractiveQAResponse[EvidencePayload]):
    pass


class VisibleExtractiveQAResponse(ExtractiveQAResponse[str]):
    passage: VisibleText


class CausalMultipleChoiceApplicableResponse(MultipleChoiceApplicableResponse):
    causal_evidence: list[EvidencePayload] = Field(min_length=1)

class BrazilianCulturalChoiceResponse(ApplicableBase, Generic[Option]):
    question: str = Field(min_length=1)
    choices: list[Option] = Field(min_length=5, max_length=5)
    answer: Literal["A", "B", "C", "D", "E"]

    @model_validator(mode="after")
    def valid_choices(self) -> "BrazilianCulturalChoiceResponse[Option]":
        _require_clean_text("question", self.question)
        _validate_choices(self.choices, ("A", "B", "C", "D", "E"), self.answer)
        return self


class BrazilianCulturalChoiceApplicableResponse(BrazilianCulturalChoiceResponse[ChoicePayload]):
    brazilian_evidence: list[EvidencePayload] = Field(min_length=1)


class FactVerificationResponse(ApplicableBase, Generic[Stimulus]):
    context: Stimulus
    claim: str = Field(min_length=1)
    answer: Literal["Verdadeiro", "Falso", "Nenhum"]

    @model_validator(mode="after")
    def valid_claim(self) -> "FactVerificationResponse[Stimulus]":
        _require_clean_text("claim", self.claim)
        return self


class FactVerificationApplicableResponse(FactVerificationResponse[EvidencePayload]):
    pass


class VisibleFactVerificationResponse(FactVerificationResponse[str]):
    context: VisibleText


class SentimentResponse(ApplicableBase):
    text: str = Field(min_length=1)
    answer: Literal["positiva", "neutra", "negativa"]

    @model_validator(mode="after")
    def valid_text(self) -> "SentimentResponse":
        _require_clean_text("text", self.text)
        return self


class SentimentApplicableResponse(SentimentResponse):
    evidence: list[EvidencePayload] = Field(min_length=1)


class IntentClassificationResponse(ApplicableBase):
    utterance: str = Field(min_length=1)
    answer: Literal[
        "geral",
        "data/hora",
        "recomendação",
        "entrega",
        "áudio",
        "calendário",
        "transporte",
        "listas",
        "clima",
        "IoT",
        "tocar/jogar",
        "culinária",
        "social",
        "email",
        "perguntas e respostas",
        "alarme",
        "notícias",
        "música",
    ]

    @model_validator(mode="after")
    def valid_utterance(self) -> "IntentClassificationResponse":
        _require_clean_text("utterance", self.utterance)
        return self


class IntentClassificationApplicableResponse(IntentClassificationResponse):
    evidence: list[EvidencePayload] = Field(min_length=1)

_LEGACY_TASK_MODELS: dict[str, type[ApplicableBase]] = {
    **{
        name: GenericApplicableResponse
        for name in LEGACY_TASK_NAMES
        if name != "reasoning"
    },
    "reasoning": ReasoningApplicableResponse,
    "multiple_choice_exact": MultipleChoiceApplicableResponse,
    "binary_qa_exact": BinaryQAApplicableResponse,
    "textual_entailment": TextualEntailmentApplicableResponse,
    "semantic_similarity": SemanticSimilarityApplicableResponse,
    "extractive_qa": ExtractiveQAApplicableResponse,
    "causal_multiple_choice": CausalMultipleChoiceApplicableResponse,
    "brazilian_cultural_choice": BrazilianCulturalChoiceApplicableResponse,
    "fact_verification_exact": FactVerificationApplicableResponse,
    "sentiment_exact": SentimentApplicableResponse,
    "intent_classification": IntentClassificationApplicableResponse,
}

_TASK_MODELS: dict[str, type[ApplicableBase]] = {
    **{name: GenericResponse for name in LEGACY_TASK_NAMES},
    "reasoning": ReasoningResponse,
    "multiple_choice_exact": MultipleChoiceResponse[Choice],
    "binary_qa_exact": VisibleBinaryQAResponse,
    "textual_entailment": VisibleTextualEntailmentResponse,
    "semantic_similarity": SemanticSimilarityResponse,
    "extractive_qa": VisibleExtractiveQAResponse,
    "causal_multiple_choice": MultipleChoiceResponse[Choice],
    "brazilian_cultural_choice": BrazilianCulturalChoiceResponse[Choice],
    "fact_verification_exact": VisibleFactVerificationResponse,
    "sentiment_exact": SentimentResponse,
    "intent_classification": IntentClassificationResponse,
}


def _response_adapter(model: type[ApplicableBase]) -> TypeAdapter[Any]:
    union = InapplicableResponse | model
    return TypeAdapter(Annotated[union, Field(discriminator="applicable")])


_TASK_ADAPTERS = {
    name: _response_adapter(model)
    for name, model in _TASK_MODELS.items()
}
_LEGACY_TASK_ADAPTERS = {
    name: _response_adapter(model)
    for name, model in _LEGACY_TASK_MODELS.items()
}


def _task_adapter(task: str, require_evidence: bool) -> TypeAdapter[Any]:
    adapters = _LEGACY_TASK_ADAPTERS if require_evidence else _TASK_ADAPTERS
    try:
        return adapters[task]
    except KeyError as exc:
        raise ValueError(f"unknown built-in task: {task}") from exc


def response_schema_for_task(task: str, *, require_evidence: bool = False) -> dict[str, Any]:
    return _task_adapter(task, require_evidence).json_schema()


def _normalize(value: str) -> str:
    value = unicodedata.normalize("NFKD", value)
    value = "".join(character for character in value if not unicodedata.combining(character))
    return " ".join(value.casefold().split())


def _evidence_key(evidence: EvidencePayload) -> tuple[str, int, int, str]:
    return evidence.section_id, evidence.start, evidence.end, evidence.quote


def _deduplicate_evidence(items: list[EvidencePayload]) -> list[EvidencePayload]:
    seen: set[tuple[str, int, int, str]] = set()
    result: list[EvidencePayload] = []
    for item in items:
        key = _evidence_key(item)
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _expand_brazilian_evidence(
    document: Document,
    items: list[EvidencePayload],
) -> list[EvidencePayload]:
    """Include one adjacent sentence when it supplies the Brazilian marker."""

    sections = {section.id: section.text for section in document.evidence_sections()}
    expanded: list[EvidencePayload] = []
    for item in items:
        section = sections[item.section_id]
        current_start = max(
            section.rfind("\n", 0, item.start),
            section.rfind(".", 0, item.start),
        ) + 1
        previous_start = max(
            section.rfind("\n", 0, max(0, current_start - 1)),
            section.rfind(".", 0, max(0, current_start - 1)),
        ) + 1
        next_period = section.find(".", item.end)
        next_newline = section.find("\n", item.end)
        possible_ends = [
            position + 1
            for position in (next_period, next_newline)
            if position >= 0
        ]
        expanded_end = min(possible_ends) if possible_ends else item.end
        candidate = item.model_copy(
            update={
                "start": previous_start,
                "end": max(item.end, expanded_end),
                "quote": section[previous_start : max(item.end, expanded_end)],
            }
        )
        expanded.append(candidate)
    return expanded


def validate_evidence(
    document: Document,
    items: list[EvidencePayload],
) -> list[EvidencePayload]:
    """Validate literal quotes and materialize reliable section-relative offsets.

    Models are often exact about the quote but approximate about character
    offsets or the section label in long documents. Preserve supplied
    coordinates when they identify the quote exactly. Otherwise prefer one
    unambiguous occurrence in the named section, then repair both the section
    ID and offsets only when the quote occurs exactly once in the document.
    """

    sections = {section.id: section.text for section in document.evidence_sections()}
    normalized: list[EvidencePayload] = []
    for item in items:
        section = sections.get(item.section_id)
        if (
            section is not None
            and item.end <= len(section)
            and section[item.start : item.end] == item.quote
        ):
            normalized.append(item)
            continue
        named_occurrences: list[int] = []
        if section is not None:
            start = section.find(item.quote)
            while start >= 0:
                named_occurrences.append(start)
                start = section.find(item.quote, start + 1)
        if len(named_occurrences) == 1:
            start = named_occurrences[0]
            normalized.append(
                item.model_copy(update={"start": start, "end": start + len(item.quote)})
            )
            continue
        occurrences: list[tuple[str, int]] = []
        for section_id, section_text in sections.items():
            start = section_text.find(item.quote)
            while start >= 0:
                occurrences.append((section_id, start))
                start = section_text.find(item.quote, start + 1)
        if not occurrences:
            insensitive_occurrences: list[tuple[str, int, str]] = []
            pattern = re.compile(re.escape(item.quote), re.IGNORECASE)
            for section_id, section_text in sections.items():
                for match in pattern.finditer(section_text):
                    insensitive_occurrences.append(
                        (section_id, match.start(), match.group(0))
                    )
            if len(insensitive_occurrences) == 1:
                section_id, start, literal_quote = insensitive_occurrences[0]
                normalized.append(
                    item.model_copy(
                        update={
                            "section_id": section_id,
                            "start": start,
                            "end": start + len(literal_quote),
                            "quote": literal_quote,
                        }
                    )
                )
                continue
        if not occurrences:
            raise ValueError("evidence_quote_mismatch")
        if len(occurrences) != 1:
            raise ValueError("ambiguous_evidence_quote")
        section_id, start = occurrences[0]
        normalized.append(
            item.model_copy(
                update={
                    "section_id": section_id,
                    "start": start,
                    "end": start + len(item.quote),
                }
            )
        )
    return normalized


def _validate_choice_evidence(
    document: Document,
    choices: list[ChoicePayload],
) -> list[EvidencePayload]:
    evidence: list[EvidencePayload] = []
    for choice in choices:
        choice_evidence = validate_evidence(document, choice.evidence)
        if not any(
            _normalize(choice.text) in _normalize(item.quote)
            for item in choice_evidence
        ):
            raise ValueError(f"choice_evidence_mismatch:{choice.label}")
        evidence.extend(choice_evidence)
    return evidence


_CAUSAL_SUPPORT = re.compile(
    r"\b(?:porque|devido|em razao|em consequencia|por isso|"
    r"caus\w*|provoc\w*|result\w*|levou|permitiu|contribuiu|decorr\w*|"
    r"because|due to|caus\w*|result\w*|led to|allowed|contributed)\b"
)
_BRAZILIAN_SUPPORT = re.compile(
    r"\b(?:brasil|brasileir\w*|brasilia|amazoni\w*|"
    r"republica federativa|sistema unico de saude|sus|ibge|tupi|guarani|"
    r"caatinga|cerrado|pantanal|carnaval|samba|bossa nova)\b"
)
_BRAZILIAN_RELATION = re.compile(
    r"\b(?:cultur\w*|histori\w*|geograf\w*|cidad\w*|servic\w*|"
    r"lingu\w*|socied\w*|orig\w*|criad\w*|desenvolv\w*|"
    r"tradici\w*|manifest\w*|esport\w*)\b"
)
_POSITIVE_SENTIMENT = re.compile(
    r"\b(?:admiravel|aclamad[oa]s?|alegr\w*|benefic\w*|bom|boa|bons|boas|"
    r"excelente\w*|excepcional\w*|feliz\w*|favoravel|melhor\w*|"
    r"otim\w*|pacific\w*|positiv\w*|prosper\w*|estabilidade|"
    r"sucesso\w*|vitor\w*)\b"
)
_NEGATIVE_SENTIMENT = re.compile(
    r"\b(?:lamentavel|criticad[oa]s?|desfavoravel|fracass\w*|infeliz\w*|"
    r"negativ\w*|pessim\w*|pior\w*|prejudic\w*|ruim|ruins|terrivel\w*|"
    r"tragic\w*)\b"
)
_GENERIC_CORRECT_CHOICE_QUESTION = re.compile(
    r"\bqual\b.*\b(?:afirmac\w*|alternativa\w*)\b.*\b(?:corret\w*|verdadeir\w*)\b"
)
_MULTIPLE_CHOICE_INSTRUCTIONS = {
    "multiple_choice_exact": "Escolha a única alternativa correta. Responda somente com A, B, C ou D.",
    "causal_multiple_choice": "Escolha a causa ou o efeito explicitamente sustentado. Responda somente com A, B, C ou D.",
    "brazilian_cultural_choice": "Escolha a alternativa correta sobre o Brasil. Responda somente com A, B, C, D ou E.",
}
_INTENT_CUES: dict[str, re.Pattern[str]] = {
    "data/hora": re.compile(r"\b(?:data|dia|horas?|horario|quando)\b"),
    "recomendação": re.compile(r"\b(?:recomend\w*|sugir\w*|indiqu\w*)\b"),
    "entrega": re.compile(r"\b(?:entrega\w*|encomenda\w*|pacote\w*|pedido\w*)\b"),
    "áudio": re.compile(r"\b(?:audio|microfone\w*|som|volume)\b"),
    "calendário": re.compile(r"\b(?:agenda\w*|calendario\w*|compromisso\w*|reuniao\w*)\b"),
    "transporte": re.compile(r"\b(?:onibus|metro|trem|transporte\w*|rota\w*|corrida\w*)\b"),
    "listas": re.compile(r"\b(?:lista\w*|item|itens)\b"),
    "clima": re.compile(r"\b(?:clima|tempo|temperatura\w*|chuva\w*|previsao)\b"),
    "IoT": re.compile(r"\b(?:iot|lampada\w*|luz(?:es)?|termostato\w*|dispositivo\w*)\b"),
    "tocar/jogar": re.compile(r"\b(?:jog\w*|partida\w*|reproduz\w*|toque)\b"),
    "culinária": re.compile(r"\b(?:receita\w*|cozinh\w*|ingrediente\w*|culinaria)\b"),
    "social": re.compile(r"\b(?:contato\w*|mensagem|social|telefon\w*|ligar)\b"),
    "email": re.compile(r"\b(?:e-?mail\w*)\b"),
    "perguntas e respostas": re.compile(
        r"\b(?:pergunta\w*|responda|saber|quem|qual|quais|quanto\w*|onde|por que)\b"
    ),
    "alarme": re.compile(r"\b(?:alarme\w*|despertador\w*|acord\w*)\b"),
    "notícias": re.compile(r"\b(?:noticia\w*|manchete\w*|jornal)\b"),
    "música": re.compile(r"\b(?:musica\w*|cancao|cancoes|banda\w*|album|artista\w*)\b"),
}
_THINK_TAG = re.compile(r"</?think>", re.IGNORECASE)
_REASONING_OUTPUT = re.compile(
    r"\A<think>\n(?P<reasoning>\S(?:.*?\S)?)\n</think>\n\n(?P<answer>\S(?:.*\S)?)\Z",
    re.DOTALL,
)
_SAFE_SYSTEM = "Você é um assistente prestativo, preciso e objetivo."
_DEICTIC_COMMAND_PREFIX = re.compile(
    r"\A\s*(?:(?:com\s+base\s+(?:em|no|na|nos|nas))|"
    r"(?:de\s+acordo\s+com)|segundo|conforme)\s+"
    r"(?:(?:o|a|este|esta|esse|essa|um|uma)\s+)?"
    r"(?:texto|documento|contexto|trecho|passagem|artigo|conteúdo|material|fonte)"
    r"(?:\s+(?:acima|abaixo|fornecid[oa]|apresentad[oa]))?\s*[,;:]\s*",
    re.IGNORECASE,
)
_DEICTIC_COMMAND_SUFFIX = re.compile(
    r"\s*,?\s*(?:conforme|como)\s+"
    r"(?:apresentad[oa]s?|informad[oa]s?|descrit[oa]s?|mencionad[oa]s?)\s+"
    r"(?:neste|nesta|nesse|nessa|no|na)\s+"
    r"(?:texto|documento|contexto|trecho|passagem|artigo|conteúdo|material|fonte)"
    r"\s*[.!?]?\s*\Z",
    re.IGNORECASE,
)
_GENERATION_ARTIFACT = re.compile(
    r"(?:\[\s*section_id\s*=|\bsource_excerpt\b|\bcontext_truncated\b|"
    r"\bdocument_id\b|\bpassage\s*:|\{?\s*evidence\s*:)",
    re.IGNORECASE,
)
_FOREIGN_ONLY_OUTPUT = re.compile(
    r"\A(?:true|false|yes|no|unknown|timeline|summary|answer)\Z",
    re.IGNORECASE,
)
_FACTUAL_NUMBER = re.compile(
    r"(?<![\w])\d+(?:(?:[ .]\d{3})+|[.,]\d+)?(?![\w])"
)
_ACRONYM = re.compile(r"\b[A-ZÁÀÂÃÉÊÍÓÔÕÚÜÇ]{2,}\b")
_ROMAN_NAMED_ENTITY = re.compile(
    r"\b[A-ZÁÀÂÃÉÊÍÓÔÕÚÜÇ][A-Za-zÀ-ÿ-]{1,}\s+"
    r"(?:I|II|III|IV|V|VI|VII|VIII|IX|X)\b"
)


@dataclass(frozen=True)
class ParsedTaskPayload:
    system: str
    instruction: str
    input: str
    output: str
    risk: Risk
    evidence: list[EvidencePayload]
    metadata: dict[str, Any] = field(default_factory=dict)


def _capitalize_first(value: str) -> str:
    for index, character in enumerate(value):
        if character.isalpha():
            return f"{value[:index]}{character.upper()}{value[index + 1:]}"
    return value


def _sanitize_command_scaffolding(value: str) -> str:
    """Remove only an anchored, semantically empty hidden-source scaffold.

    The substantive command is preserved verbatim. References elsewhere in a
    command remain invalid and are rejected by ``candidate_source_reference``.
    """

    sanitized = _DEICTIC_COMMAND_PREFIX.sub("", value, count=1)
    sanitized = _DEICTIC_COMMAND_SUFFIX.sub("", sanitized, count=1).strip()
    if not sanitized:
        raise ValueError("empty_command_after_source_scaffolding")
    return _capitalize_first(sanitized)


def _sanitize_hidden_source_scaffolding(
    task: str,
    value: ApplicableBase,
) -> ApplicableBase:
    # Generated system prompts are not task content. Canonicalizing them avoids
    # leaking novel deictic variants that a finite phrase detector cannot
    # enumerate, while the raw response remains available in attempt storage.
    if _THINK_TAG.search(value.system):
        issue = "misplaced_reasoning_tags" if task == "reasoning" else "unexpected_reasoning_tags"
        raise ValueError(issue)
    updates: dict[str, str] = {"system": _SAFE_SYSTEM}
    if isinstance(value, GenericResponse):
        updates["instruction"] = _sanitize_command_scaffolding(value.instruction)
    elif isinstance(
        value,
        (
            MultipleChoiceResponse,
            BinaryQAResponse,
            ExtractiveQAResponse,
            BrazilianCulturalChoiceResponse,
        ),
    ):
        updates["question"] = _sanitize_command_scaffolding(value.question)
    return value.model_copy(update=updates) if updates else value


def _format_choices(choices: Sequence[Choice]) -> str:
    return "\n".join(f"{choice.label}) {choice.text}" for choice in choices)


def _render_stimulus(
    document: Document, value: str | EvidencePayload
) -> tuple[str, list[EvidencePayload]]:
    if isinstance(value, str):
        return value, []
    evidence = validate_evidence(document, [value])
    return evidence[0].quote, evidence


def _validate_generic_output_grounding(
    document: Document,
    output: str,
    evidence: list[EvidencePayload],
) -> None:
    """Require objective factual anchors in an answer to occur in its evidence.

    This deliberately targets high-precision anchors rather than demanding
    lexical identity for a legitimate paraphrase: every Arabic number (with
    locale formatting normalized), acronym, and name carrying a regnal Roman
    numeral in the answer must occur in the literal evidence.
    """

    evidence_text = "\n".join(item.quote for item in evidence)
    def number_keys(value: str) -> set[str]:
        normalized_value = _normalize(value)
        keys: set[str] = set()
        for match in _FACTUAL_NUMBER.finditer(normalized_value):
            digits = re.sub(r"\D", "", match.group(0))
            suffix = normalized_value[match.end() :]
            if (
                digits.isdigit()
                and int(digits) <= 100
                and re.match(r"[.)]\s", suffix)
            ):
                continue
            keys.add(digits)
        return keys

    evidence_numbers = number_keys(evidence_text)
    missing_numbers = sorted(
        number_keys(output) - evidence_numbers
    )
    if missing_numbers:
        raise ValueError(f"ungrounded_output_number:{missing_numbers[0]}")

    normalized_evidence = _normalize(evidence_text)
    for pattern in (_ACRONYM, _ROMAN_NAMED_ENTITY):
        for match in pattern.finditer(output):
            anchor = _normalize(match.group(0))
            if anchor not in normalized_evidence:
                raise ValueError(f"ungrounded_output_entity:{match.group(0)}")


def _metadata(
    task: str,
    *,
    reference_values: list[str],
    visible_source_quotes: list[str],
    **values: Any,
) -> dict[str, Any]:
    return {
        "task_contract": {
            "task": task,
            "reference_values": reference_values,
            "visible_source_quotes": visible_source_quotes,
            **values,
        }
    }


def _render_applicable(
    task: str,
    value: ApplicableBase,
    document: Document,
) -> ParsedTaskPayload:
    if isinstance(value, GenericResponse):
        if any(
            _GENERATION_ARTIFACT.search(item)
            for item in (value.instruction, value.input, value.output)
        ):
            raise ValueError("generation_artifact_in_candidate")
        normalized_instruction = _normalize(value.instruction)
        line_fields_requested = (
            "topico" in normalized_instruction
            or "campo: valor" in normalized_instruction
        )
        if task in {"information_extraction", "structured_extraction"} and line_fields_requested:
            field_lines = [
                line.strip()
                for line in value.output.splitlines()
                if line.strip()
            ]
            multiple_fields_on_one_line = (
                len(field_lines) == 1 and field_lines[0].count(":") > 1
            )
            if (
                not field_lines
                or any(":" not in line for line in field_lines)
                or multiple_fields_on_one_line
            ):
                raise ValueError("invalid_extraction_field_lines")
        semicolon_fields_requested = "campo = valor" in normalized_instruction
        if (
            task in {"information_extraction", "structured_extraction"}
            and semicolon_fields_requested
        ):
            field_pairs = [
                pair.strip()
                for pair in value.output.split(";")
                if pair.strip()
            ]
            multiple_fields_without_separator = (
                len(field_pairs) == 1 and field_pairs[0].count("=") > 1
            )
            if (
                not field_pairs
                or any(pair.count("=") != 1 for pair in field_pairs)
                or multiple_fields_without_separator
                or "\n" in value.output
            ):
                raise ValueError("invalid_extraction_field_pairs")
        if task == "structured_extraction" and "json" in normalized_instruction:
            try:
                structured_output = json.loads(value.output)
            except json.JSONDecodeError as exc:
                raise ValueError("invalid_structured_extraction_json") from exc
            if not isinstance(structured_output, (dict, list)):
                raise ValueError("invalid_structured_extraction_json")
        if _FOREIGN_ONLY_OUTPUT.fullmatch(value.output):
            raise ValueError("non_brazilian_portuguese_output")
        evidence = []
        if isinstance(value, GenericApplicableResponse):
            evidence = validate_evidence(document, value.evidence)
            _validate_generic_output_grounding(document, value.output, evidence)
        return ParsedTaskPayload(
            system=value.system,
            instruction=value.instruction,
            input=value.input,
            output=value.output,
            risk=value.risk,
            evidence=evidence,
            metadata=_metadata(
                task,
                reference_values=[value.system, value.instruction, value.input, value.output],
                visible_source_quotes=[],
            ),
        )

    if isinstance(value, (MultipleChoiceResponse, BrazilianCulturalChoiceResponse)):
        if _GENERIC_CORRECT_CHOICE_QUESTION.search(_normalize(value.question)):
            raise ValueError("multiple_choice_requires_specific_relation")
        evidence = []
        task_metadata: dict[str, Any] = {}
        if isinstance(
            value, (MultipleChoiceApplicableResponse, BrazilianCulturalChoiceApplicableResponse)
        ):
            evidence = _validate_choice_evidence(document, value.choices)
        if isinstance(value, CausalMultipleChoiceApplicableResponse):
            causal_evidence = validate_evidence(document, value.causal_evidence)
            causal_text = _normalize(" ".join(item.quote for item in causal_evidence))
            if _CAUSAL_SUPPORT.search(causal_text) is None:
                raise ValueError("missing_explicit_causal_support")
            correct_choice = next(choice for choice in value.choices if choice.label == value.answer)
            if _normalize(correct_choice.text) not in causal_text:
                raise ValueError("causal_evidence_does_not_support_correct_choice")
            evidence.extend(causal_evidence)
            task_metadata["causal_supported"] = True
        if isinstance(value, BrazilianCulturalChoiceApplicableResponse):
            brazilian_evidence = validate_evidence(document, value.brazilian_evidence)
            brazilian_text = _normalize(" ".join(item.quote for item in brazilian_evidence))
            if _BRAZILIAN_SUPPORT.search(brazilian_text) is None:
                expanded = _expand_brazilian_evidence(document, brazilian_evidence)
                expanded_text = _normalize(" ".join(item.quote for item in expanded))
                if (
                    _BRAZILIAN_SUPPORT.search(expanded_text) is None
                    or _BRAZILIAN_RELATION.search(expanded_text) is None
                ):
                    raise ValueError("missing_explicit_brazilian_content")
                brazilian_evidence = expanded
            evidence.extend(brazilian_evidence)
            task_metadata["brazilian_supported"] = True
        return ParsedTaskPayload(
            system=value.system,
            instruction=_MULTIPLE_CHOICE_INSTRUCTIONS[task],
            input=f"Pergunta:\n{value.question}\n\nAlternativas:\n{_format_choices(value.choices)}",
            output=value.answer,
            risk=value.risk,
            evidence=_deduplicate_evidence(evidence),
            metadata=_metadata(
                task,
                reference_values=[value.system, value.question, *(choice.text for choice in value.choices)],
                visible_source_quotes=[item.quote for item in evidence],
                choice_labels=[choice.label for choice in value.choices],
                **task_metadata,
            ),
        )

    if isinstance(value, BinaryQAResponse):
        passage, evidence = _render_stimulus(document, value.passage)
        return ParsedTaskPayload(
            system=value.system,
            instruction="Responda à pergunta usando exatamente Sim ou Não.",
            input=f"Passagem:\n{passage}\n\nPergunta:\n{value.question}",
            output=value.answer,
            risk=value.risk,
            evidence=evidence,
            metadata=_metadata(
                task,
                reference_values=[value.system, value.question],
                visible_source_quotes=[passage],
            ),
        )

    if isinstance(value, TextualEntailmentResponse):
        premise, evidence = _render_stimulus(document, value.premise)
        if isinstance(value, TextualEntailmentApplicableResponse):
            evidence.extend(validate_evidence(document, value.evidence))
        if (
            _normalize(value.hypothesis) == _normalize(premise)
            and value.answer != "Implicação"
        ):
            raise ValueError("identical_premise_requires_entailment")
        return ParsedTaskPayload(
            system=value.system,
            instruction=(
                "Classifique a relação usando exatamente Implicação, Contradição ou Nenhuma."
            ),
            input=f"Premissa:\n{premise}\n\nHipótese:\n{value.hypothesis}",
            output=value.answer,
            risk=value.risk,
            evidence=_deduplicate_evidence(evidence),
            metadata=_metadata(
                task,
                reference_values=[value.system, value.hypothesis],
                visible_source_quotes=[premise],
            ),
        )

    if isinstance(value, SemanticSimilarityResponse):
        evidence = []
        if isinstance(value, SemanticSimilarityApplicableResponse):
            sentence_1_evidence = validate_evidence(document, value.sentence_1_evidence)
            sentence_2_evidence = validate_evidence(document, value.sentence_2_evidence)
            if not any(
                _normalize(value.sentence_1) in _normalize(item.quote)
                for item in sentence_1_evidence
            ):
                raise ValueError("sentence_1_evidence_mismatch")
            if not any(
                _normalize(value.sentence_2) in _normalize(item.quote)
                for item in sentence_2_evidence
            ):
                raise ValueError("sentence_2_evidence_mismatch")
            evidence = _deduplicate_evidence([*sentence_1_evidence, *sentence_2_evidence])
        if _normalize(value.sentence_1) == _normalize(value.sentence_2) and value.answer != "5":
            raise ValueError("identical_sentences_require_score_five")
        return ParsedTaskPayload(
            system=value.system,
            instruction=(
                "Avalie a similaridade semântica pela rubrica de 1 a 5 e responda somente com o número."
            ),
            input=f"Sentença 1:\n{value.sentence_1}\n\nSentença 2:\n{value.sentence_2}",
            output=value.answer,
            risk=value.risk,
            evidence=evidence,
            metadata=_metadata(
                task,
                reference_values=[value.system, value.sentence_1, value.sentence_2],
                visible_source_quotes=[item.quote for item in evidence],
            ),
        )

    if isinstance(value, ExtractiveQAResponse):
        passage, evidence = _render_stimulus(document, value.passage)
        return ParsedTaskPayload(
            system=value.system,
            instruction="Extraia da passagem somente o trecho literal que responde à pergunta.",
            input=f"Passagem:\n{passage}\n\nPergunta:\n{value.question}",
            output=value.answer,
            risk=value.risk,
            evidence=evidence,
            metadata=_metadata(
                task,
                reference_values=[value.system, value.question],
                visible_source_quotes=[passage],
            ),
        )

    if isinstance(value, FactVerificationResponse):
        context, evidence = _render_stimulus(document, value.context)
        if (
            _normalize(value.claim) == _normalize(context)
            and value.answer != "Verdadeiro"
        ):
            raise ValueError("identical_context_requires_true")
        return ParsedTaskPayload(
            system=value.system,
            instruction="Classifique a afirmação usando exatamente Verdadeiro, Falso ou Nenhum.",
            input=f"Contexto:\n{context}\n\nAfirmação:\n{value.claim}",
            output=value.answer,
            risk=value.risk,
            evidence=evidence,
            metadata=_metadata(
                task,
                reference_values=[value.system, value.claim],
                visible_source_quotes=[context],
            ),
        )

    if isinstance(value, SentimentResponse):
        normalized_text = _normalize(value.text)
        evidence = []
        if isinstance(value, SentimentApplicableResponse):
            evidence = validate_evidence(document, value.evidence)
            supported = _normalize(" ".join(item.quote for item in evidence))
            if normalized_text not in supported:
                raise ValueError("sentiment_text_not_supported")
        has_positive = _POSITIVE_SENTIMENT.search(normalized_text) is not None
        has_negative = _NEGATIVE_SENTIMENT.search(normalized_text) is not None
        if value.answer == "positiva" and not (has_positive and not has_negative):
            raise ValueError("positive_sentiment_not_expressed")
        if value.answer == "negativa" and not (has_negative and not has_positive):
            raise ValueError("negative_sentiment_not_expressed")
        if value.answer == "neutra" and has_positive != has_negative:
            raise ValueError("neutral_sentiment_has_explicit_polarity")
        return ParsedTaskPayload(
            system=value.system,
            instruction="Classifique a polaridade expressa usando somente positiva, neutra ou negativa.",
            input=f"Texto:\n{value.text}",
            output=value.answer,
            risk=value.risk,
            evidence=evidence,
            metadata=_metadata(
                task,
                reference_values=[value.system],
                visible_source_quotes=[value.text],
            ),
        )

    if isinstance(value, IntentClassificationResponse):
        evidence = (
            validate_evidence(document, value.evidence)
            if isinstance(value, IntentClassificationApplicableResponse)
            else []
        )
        cue = _INTENT_CUES.get(value.answer)
        if cue is not None and cue.search(_normalize(value.utterance)) is None:
            raise ValueError("intent_label_not_expressed")
        return ParsedTaskPayload(
            system=value.system,
            instruction="Classifique a intenção da solicitação usando somente uma classe permitida.",
            input=f"Solicitação:\n{value.utterance}",
            output=value.answer,
            risk=value.risk,
            evidence=evidence,
            metadata=_metadata(
                task,
                reference_values=[value.system, value.utterance],
                visible_source_quotes=[item.quote for item in evidence],
            ),
        )

    raise TypeError(f"unsupported applicable response for task {task}")


def _validate_reasoning_and_think_tags(task: str, parsed: ParsedTaskPayload) -> None:
    non_output = [parsed.system, parsed.instruction, parsed.input]
    if task == "reasoning":
        if any(_THINK_TAG.search(value) for value in non_output):
            raise ValueError("misplaced_reasoning_tags")
        match = _REASONING_OUTPUT.fullmatch(parsed.output)
        if match is None:
            raise ValueError("invalid_reasoning_format")
        if not match.group("reasoning").strip() or not match.group("answer").strip():
            raise ValueError("invalid_reasoning_format")
        return
    if any(
        _THINK_TAG.search(value)
        for value in [*non_output, parsed.output]
    ):
        raise ValueError("unexpected_reasoning_tags")


def validate_task_response(
    task: str,
    payload: dict[str, Any],
    document: Document,
    *,
    require_evidence: bool = False,
) -> ParsedTaskPayload | InapplicableTaskResult:
    adapter = _task_adapter(task, require_evidence)
    value = adapter.validate_python(payload, strict=True)
    if isinstance(value, InapplicableResponse):
        return InapplicableTaskResult(reason=value.reason)
    value = _sanitize_hidden_source_scaffolding(task, value)
    parsed = _render_applicable(task, value, document)
    _validate_reasoning_and_think_tags(task, parsed)
    if any(
        _GENERATION_ARTIFACT.search(item)
        for item in (parsed.instruction, parsed.input, parsed.output)
    ):
        raise ValueError("generation_artifact_in_candidate")
    contract = parsed.metadata.get("task_contract")
    reference_values = (
        contract.get("reference_values", [])
        if isinstance(contract, dict)
        else [parsed.system, parsed.instruction, parsed.input]
    )
    if candidate_source_reference(
        *(str(item) for item in reference_values),
        parsed.output,
    ):
        raise ValueError("source_reference_in_candidate")
    return parsed


def exact_output_issue(task: str, output: str) -> str | None:
    allowed = EXACT_OUTPUTS.get(task)
    if allowed is None:
        return None
    if task == "extractive_qa":
        return "invalid_extractive_output" if not output or output != output.strip() else None
    return None if output in allowed else "invalid_exact_output"


def candidate_contract_reference_values(candidate: SFTCandidate) -> list[str]:
    contract = candidate.metadata.get("task_contract")
    if candidate.metadata.get("recipe") == "assigned-v1" and isinstance(contract, dict):
        # Visible stimuli may be named naturally ("o trecho acima"); only
        # generator-written text without a visible stimulus is checked.
        return [str(value) for value in contract.get("reference_values") or []]
    if candidate.task in EXACT_TASK_NAMES and isinstance(contract, dict):
        values = contract.get("reference_values")
        if isinstance(values, list) and all(isinstance(value, str) for value in values):
            return [*values, candidate.output]
    return [
        candidate.instruction,
        candidate.input,
        candidate.output,
        *(message.content for message in candidate.messages),
    ]
