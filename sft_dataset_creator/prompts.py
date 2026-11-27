"""Prompts sent to generation and model smoke-test requests.

Keep generation guidance aligned with the corresponding response schemas.
"""

import json
from dataclasses import dataclass, replace
from typing import Any

from sft_dataset_creator.task_contracts import CANONICAL_TASK_NAMES


DEFAULT_SFT_SYSTEM_PROMPT = "Você é um assistente prestativo, preciso e objetivo."


def without_evidence_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Convert a legacy generation example to the format without source evidence."""
    result = payload.copy()
    for field in (
        "evidence",
        "sentence_1_evidence",
        "sentence_2_evidence",
        "causal_evidence",
        "brazilian_evidence",
    ):
        result.pop(field, None)
    if "choices" in result:
        result["choices"] = [
            {key: value for key, value in choice.items() if key != "evidence"}
            for choice in result["choices"]
        ]
    for field in ("passage", "premise", "context"):
        value = result.get(field)
        if isinstance(value, dict):
            result[field] = value["quote"]
    return result


_GENERATOR_SYSTEM_PROMPT_BASE = """
Você cria um único exemplo de alta qualidade para fine-tuning supervisionado a
partir de uma fonte oculta. Retorne somente JSON compatível com o schema.

Requisitos:
- Use apenas informações sustentadas por source_excerpt.
- Produza conteúdo natural em português do Brasil.
- Crie formulações originais; não copie perguntas nem respostas do PoETa ou de
  qualquer benchmark.
- O campo system deve definir o comportamento do assistente sem revelar a
  resposta nem a fonte oculta.
- Nunca faça referência deíctica à fonte oculta. Não escreva "segundo o texto
  fornecido", "com base no documento", "no trecho acima" ou equivalentes.
- Comece instruction ou question diretamente pelo verbo ou pela pergunta
  substantiva. Não use preâmbulos como "com base no texto". No campo system,
  descreva somente o comportamento permanente do assistente; não mencione
  texto, documento, contexto, trecho, passagem, artigo, material ou fonte.
{source_guidance}
- Execute internamente o procedimento de task_guidance antes de montar a
  resposta. Não serialize as etapas internas e não crie campos analysis,
  reasoning, checklist, rationale, scratchpad ou equivalentes.
- Se a fonte não sustentar integralmente a task, retorne somente a variante
  applicable=false com reason="insufficient_source_support".
- Se a task for aplicável, retorne a variante applicable=true completa.
""".strip()

_SOURCE_GUIDANCE = """
- Quando o schema pedir passage, context ou premise, copie um trecho da fonte
  como texto simples para esse campo. Esse trecho será exibido ao usuário.
- Nos campos exibidos ao usuário, use rótulos naturais em português e mantenha
  fora do exemplo os cabeçalhos e metadados técnicos da geração.
""".strip()

_LEGACY_SOURCE_GUIDANCE = """
- Quando o schema pedir passage, context ou premise, copie literalmente um
  trecho da fonte para esse campo. Esse trecho será um estímulo visível ao
  usuário e não deve ser confundido com a fonte oculta completa.
- Nos campos user-facing, nunca copie cabeçalhos técnicos como
  "[section_id=...]", nem escreva chaves/valores de evidence, source_excerpt,
  document_id ou context_truncated. Use rótulos naturais em português.
- Evidências usam offsets relativos à seção indicada. quote deve ser exatamente
  source_excerpt[section_id][start:end], sem aparar nem alterar caracteres.
- Cada afirmação factual e cada alternativa deve ter evidência correspondente.
- Antes de responder, confira que todo número, data, sigla e nome com numeral
  romano usado em output aparece literalmente em pelo menos um evidence.quote;
  inclua os spans necessários ou remova o detalhe não evidenciado.
""".strip()

_GENERATOR_FORMAT = """
- Não use <think> nem </think> em nenhum campo.
- Respostas exatas não podem conter espaços externos, pontuação, prefixos,
  explicações ou texto adicional.
""".strip()

_REASONING_FORMAT = """
- Esta é a única task que permite tags de raciocínio.
- output deve conter exatamente um bloco <think> com raciocínio conciso e
  verificável, seguido de uma resposta final autossuficiente.
- O conteúdo de <think> é uma justificativa didática pública de uma a três
  frases, baseada {reasoning_source}, e não uma transcrição de raciocínio privado.
  Escreva essa justificativa explicitamente; não a omita nem deixe a tag vazia.
- Use tags somente em output, nunca em system, instruction ou input.
- Use exatamente esta estrutura:
  "<think>\nEtapas necessárias do raciocínio.\n</think>\n\nResposta final."
- As quebras de linha mostradas nessa estrutura são obrigatórias: <think> e
  </think> devem ocupar linhas próprias, seguidas por exatamente uma linha em
  branco antes da resposta final.
- Não mencione a fonte oculta dentro nem fora do bloco.
- Prefira temas brasileiros cultural e praticamente relevantes quando houver
  suporte: cultura, história, geografia, cidadania, serviços públicos, ciência,
  educação financeira e problemas quantitativos cotidianos.
""".strip()


def _generator_prompt(*, reasoning: bool, require_evidence: bool) -> str:
    source_guidance = _LEGACY_SOURCE_GUIDANCE if require_evidence else _SOURCE_GUIDANCE
    common = _GENERATOR_SYSTEM_PROMPT_BASE.format(source_guidance=source_guidance)
    if not reasoning:
        return f"{common}\n{_GENERATOR_FORMAT}"
    reasoning_source = "nas evidências" if require_evidence else "no conteúdo da fonte"
    return f"{common}\n{_REASONING_FORMAT.format(reasoning_source=reasoning_source)}"


GENERATOR_SYSTEM_PROMPT = _generator_prompt(reasoning=False, require_evidence=False)
REASONING_GENERATOR_SYSTEM_PROMPT = _generator_prompt(reasoning=True, require_evidence=False)
LEGACY_GENERATOR_SYSTEM_PROMPT = _generator_prompt(reasoning=False, require_evidence=True)
LEGACY_REASONING_GENERATOR_SYSTEM_PROMPT = _generator_prompt(reasoning=True, require_evidence=True)


@dataclass(frozen=True)
class _EvidenceInstruction:
    legacy: str
    current: str = ""


@dataclass(frozen=True)
class _TaskInstructionSpec:
    """Immutable source used to render one task's generation guidance."""

    objective: str | _EvidenceInstruction
    procedure: tuple[str | _EvidenceInstruction, ...]
    checks: tuple[str | _EvidenceInstruction, ...]
    demonstration_source: str
    demonstration_payload_json: str


_DEMO_SECTION_ID = "demo"
_DEMO_SYSTEM = DEFAULT_SFT_SYSTEM_PROMPT


def _demo_evidence(source: str, quote: str) -> dict[str, object]:
    """Build exact demonstration offsets and fail fast on ambiguous quotes."""

    if source.count(quote) != 1:
        raise ValueError(f"demonstration quote must occur exactly once: {quote!r}")
    start = source.index(quote)
    return {
        "section_id": _DEMO_SECTION_ID,
        "start": start,
        "end": start + len(quote),
        "quote": quote,
    }


def _generic_demo(
    source: str,
    *,
    instruction: str,
    input: str,
    output: str,
    quotes: tuple[str, ...],
) -> dict[str, object]:
    return {
        "applicable": True,
        "system": _DEMO_SYSTEM,
        "risk": "low",
        "instruction": instruction,
        "input": input,
        "output": output,
        "evidence": [_demo_evidence(source, quote) for quote in quotes],
    }


def _demo_choice(
    source: str,
    label: str,
    text: str,
    *,
    correct: bool,
    quote: str,
) -> dict[str, object]:
    return {
        "label": label,
        "text": text,
        "is_correct": correct,
        "evidence": [_demo_evidence(source, quote)],
    }


def _instruction_spec(
    objective: str | _EvidenceInstruction,
    procedure: tuple[str | _EvidenceInstruction, ...],
    checks: tuple[str | _EvidenceInstruction, ...],
    source: str,
    payload: dict[str, Any],
) -> _TaskInstructionSpec:
    return _TaskInstructionSpec(
        objective=objective,
        procedure=procedure,
        checks=checks,
        demonstration_source=source,
        demonstration_payload_json=json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
    )


def _instruction_text(line: str | _EvidenceInstruction, *, require_evidence: bool) -> str:
    if isinstance(line, _EvidenceInstruction):
        return line.legacy if require_evidence else line.current
    return line


def _instruction_lines(
    lines: tuple[str | _EvidenceInstruction, ...], *, require_evidence: bool
) -> tuple[str, ...]:
    result: list[str] = []
    for line in lines:
        text = _instruction_text(line, require_evidence=require_evidence)
        if text:
            result.append(text)
    return tuple(result)


def _current_instruction_spec(spec: _TaskInstructionSpec) -> _TaskInstructionSpec:
    payload = without_evidence_payload(json.loads(spec.demonstration_payload_json))
    return replace(
        spec,
        objective=_instruction_text(spec.objective, require_evidence=False),
        procedure=_instruction_lines(spec.procedure, require_evidence=False),
        checks=_instruction_lines(spec.checks, require_evidence=False),
        demonstration_payload_json=json.dumps(payload, ensure_ascii=False, indent=2),
    )


def _render_task_instruction(spec: _TaskInstructionSpec, *, require_evidence: bool = False) -> str:
    objective = _instruction_text(spec.objective, require_evidence=require_evidence)
    procedure = "\n".join(
        f"{index}. {step}" for index, step in enumerate(
            _instruction_lines(spec.procedure, require_evidence=require_evidence), start=1
        )
    )
    checks = "\n".join(
        f"- {check}" for check in _instruction_lines(spec.checks, require_evidence=require_evidence)
    )
    demo_heading = (
        "Exemplo demonstrativo — não copie conteúdo, respostas ou offsets"
        if require_evidence else "Exemplo demonstrativo — não copie conteúdo ou respostas"
    )
    return (
        f"Objetivo\n{objective}\n\n"
        "Procedimento interno — não serialize estas etapas\n"
        f"{procedure}\n\n"
        "Autoverificação antes de responder\n"
        f"{checks}\n\n"
        f"{demo_heading}\n"
        "Fonte demonstrativa isolada:\n"
        f"[section_id={_DEMO_SECTION_ID}]\n{spec.demonstration_source}\n\n"
        "Resposta JSON completa do exemplo:\n"
        f"{spec.demonstration_payload_json}"
    )


_CAPITAL_SOURCE = (
    "Brasília é a capital federal do Brasil. "
    "Salvador foi a primeira capital do Brasil. "
    "O Rio de Janeiro foi capital antes de Brasília. "
    "Manaus é a capital do Amazonas."
)
_HISTORY_SOURCE = (
    "Em 1500, a expedição de Pedro Álvares Cabral chegou ao território brasileiro. "
    "Em 1822, o Brasil declarou sua independência. "
    "Em 1889, foi proclamada a República. "
    "Em 1988, foi promulgada a atual Constituição."
)
_FEDERATION_SOURCE = (
    "A federação brasileira reúne a União, os estados, o Distrito Federal e os municípios. "
    "Cada ente possui competências definidas pela Constituição."
)
_CULTURE_SOURCE = (
    "O samba é reconhecido como um gênero musical brasileiro. "
    "O frevo é uma manifestação cultural associada a Pernambuco. "
    "O carimbó é uma tradição musical do Pará."
)
_CAUSAL_SOURCE = (
    "A transferência da capital para Brasília levou à interiorização administrativa. "
    "A Constituição de 1988 ampliou direitos civis. "
    "A abolição da escravidão ocorreu em 1888. "
    "A Proclamação da República ocorreu em 1889."
)
_BRAZILIAN_CULTURE_SOURCE = (
    "No Brasil, o samba é reconhecido como símbolo nacional. "
    "O frevo tem forte associação com Pernambuco. "
    "O carimbó é tradicional no Pará. "
    "O fandango está presente no litoral do Paraná. "
    "O maracatu possui raízes históricas em Pernambuco."
)
_SENTIMENT_SOURCE = (
    "A exposição recebeu avaliação excelente do público. "
    "A segunda mostra foi descrita de forma neutra no relatório."
)

_CAPITAL_QUOTE = "Brasília é a capital federal do Brasil."
_SALVADOR_QUOTE = "Salvador foi a primeira capital do Brasil."
_RIO_QUOTE = "O Rio de Janeiro foi capital antes de Brasília."
_MANAUS_QUOTE = "Manaus é a capital do Amazonas."
_INDEPENDENCE_QUOTE = "Em 1822, o Brasil declarou sua independência."
_REPUBLIC_QUOTE = "Em 1889, foi proclamada a República."
_CONSTITUTION_QUOTE = "Em 1988, foi promulgada a atual Constituição."
_FEDERATION_QUOTE = (
    "A federação brasileira reúne a União, os estados, o Distrito Federal e os municípios."
)

_LEGACY_TASK_INSTRUCTION_SPECS = {
    "definition": _instruction_spec(
        "Criar uma definição precisa de um termo ou entidade central, sem adicionar propriedades não sustentadas.",
        (
            "Escolha um termo que possua definição explícita ou função inequívoca na fonte.",
            "Separe a propriedade essencial de detalhes apenas relacionados.",
            "Formule uma instrução autossuficiente e redija uma definição curta.",
            _EvidenceInstruction(
                "Associe evidência literal a cada propriedade afirmada na resposta.",
            ),
        ),
        (
            "A resposta define exatamente o termo solicitado e não apenas o descreve lateralmente.",
            _EvidenceInstruction(
                "Todos os nomes, números e atributos da definição aparecem nas evidências.",
                "A definição usa atributos precisos e suficientes para distinguir o conceito.",
            ),
        ),
        _CAPITAL_SOURCE,
        _generic_demo(
            _CAPITAL_SOURCE,
            instruction="Defina Brasília e indique sua função política.",
            input="",
            output=_CAPITAL_QUOTE,
            quotes=(_CAPITAL_QUOTE,),
        ),
    ),
    "closed_qa": _instruction_spec(
        "Criar uma pergunta fechada não trivial com uma única resposta factual.",
        (
            "Localize primeiro uma resposta explícita e inequívoca.",
            "Verifique se nenhuma outra entidade da fonte também responderia à mesma pergunta.",
            "Redija a pergunta sem mencionar a fonte oculta.",
            _EvidenceInstruction(
                "Responda diretamente e anexe o span que sustenta a resposta.",
                "Responda diretamente à pergunta.",
            ),
        ),
        (
            "A pergunta admite uma única resposta sustentada.",
            _EvidenceInstruction(
                "A saída não contém justificativa desnecessária nem fatos sem evidência.",
                "A saída contém apenas os detalhes necessários para responder à pergunta.",
            ),
        ),
        _CAPITAL_SOURCE,
        _generic_demo(
            _CAPITAL_SOURCE,
            instruction="Qual cidade é a capital federal do Brasil?",
            input="",
            output="Brasília.",
            quotes=(_CAPITAL_QUOTE,),
        ),
    ),
    "summarization": _instruction_spec(
        "Criar um resumo focado que preserve os fatos centrais do recorte solicitado.",
        (
            "Defina um escopo específico antes de resumir.",
            "Liste internamente os fatos indispensáveis e descarte detalhes periféricos.",
            "Redija uma síntese coesa sem introduzir relações novas.",
            _EvidenceInstruction(
                "Confira separadamente cada nome, data e evento contra as evidências.",
                "Confira a precisão de cada nome, data e evento.",
            ),
        ),
        (
            "O resumo cobre o escopo pedido sem virar uma enumeração desconexa.",
            _EvidenceInstruction(
                "Toda data ou relação temporal da saída possui evidência literal.",
            ),
        ),
        _HISTORY_SOURCE,
        _generic_demo(
            _HISTORY_SOURCE,
            instruction="Resuma os três marcos políticos posteriores a 1800.",
            input="",
            output=(
                "O Brasil declarou sua independência em 1822, proclamou a República "
                "em 1889 e promulgou a atual Constituição em 1988."
            ),
            quotes=(_INDEPENDENCE_QUOTE, _REPUBLIC_QUOTE, _CONSTITUTION_QUOTE),
        ),
    ),
    "information_extraction": _instruction_spec(
        "Extrair informações factuais em uma estrutura explicitamente solicitada.",
        (
            "Defina campos cujos valores estejam claramente presentes na fonte.",
            "Localize um valor literal para cada campo antes de formular a tarefa.",
            "Escolha uma estrutura simples e informe-a na instrução.",
            "Preencha somente os campos pedidos em uma linha, usando Campo = valor e separando os pares com ponto e vírgula.",
            "Releia a saída e remova conectores, palavras estrangeiras acidentais e qualquer texto entre um valor e o próximo ponto e vírgula.",
        ),
        (
            "Nenhum campo está vazio, inferido ou fora do escopo.",
            "A estrutura da saída corresponde exatamente à estrutura solicitada.",
            "Cada campo possui um sinal de igual e campos consecutivos são separados por ;, sem quebras de linha.",
        ),
        _CAPITAL_SOURCE,
        _generic_demo(
            _CAPITAL_SOURCE,
            instruction="Extraia as capitais no formato Campo = valor, separando os pares com ponto e vírgula.",
            input="",
            output="Capital atual = Brasília; Primeira capital = Salvador",
            quotes=(_CAPITAL_QUOTE, _SALVADOR_QUOTE),
        ),
    ),
    "comparison": _instruction_spec(
        "Comparar dois elementos somente em dimensões sustentadas para ambos.",
        (
            "Escolha os dois elementos e uma dimensão comum de comparação.",
            _EvidenceInstruction(
                "Reúna evidência independente para cada lado.",
                "Busque informações sobre os dois lados nos mesmos eixos de comparação.",
            ),
            "Diferencie semelhanças de diferenças e não converta cronologia em causalidade.",
            _EvidenceInstruction(
                "Redija uma comparação equilibrada e rastreie cada afirmação ao span correspondente.",
                "Redija uma comparação equilibrada.",
            ),
        ),
        (
            _EvidenceInstruction(
                "Os dois lados aparecem na resposta e possuem evidência.",
                "A resposta compara os dois lados.",
            ),
            "Datas, números e relações comparativas não extrapolam a fonte.",
        ),
        _CAPITAL_SOURCE,
        _generic_demo(
            _CAPITAL_SOURCE,
            instruction="Compare os papéis históricos de Brasília e Salvador como capitais.",
            input="",
            output=(
                "Brasília é a capital federal atual, enquanto Salvador foi a primeira "
                "capital do Brasil."
            ),
            quotes=(_CAPITAL_QUOTE, _SALVADOR_QUOTE),
        ),
    ),
    "classification": _instruction_spec(
        "Criar uma classificação com rótulo claro e diretamente justificável.",
        (
            "Defina uma categoria que possa ser reconhecida por uma propriedade explícita.",
            "Selecione o item a classificar e identifique o sinal textual decisivo.",
            "Formule a tarefa com o conjunto de rótulos ou critério necessário.",
            _EvidenceInstruction(
                "Retorne somente o rótulo ou classificação solicitada e sua evidência.",
                "Retorne somente o rótulo ou a classificação solicitada.",
            ),
        ),
        (
            "O rótulo decorre de uma propriedade expressa, não de conhecimento externo.",
            "A categoria e a granularidade são compatíveis com a instrução.",
        ),
        _CULTURE_SOURCE,
        _generic_demo(
            _CULTURE_SOURCE,
            instruction="Classifique o samba como gênero musical, local ou instituição.",
            input="",
            output="gênero musical",
            quotes=("O samba é reconhecido como um gênero musical brasileiro.",),
        ),
    ),
    "timeline": _instruction_spec(
        "Criar uma cronologia com exatamente quatro eventos datados em ordem temporal.",
        (
            "Confirme que há pelo menos quatro eventos com datas explícitas.",
            _EvidenceInstruction(
                "Selecione exatamente quatro e copie uma frase completa para cada evidência.",
                "Selecione exatamente quatro eventos.",
            ),
            "Ordene os eventos pela data, sem criar relações causais.",
            "Produza quatro itens e não acrescente introdução, conclusão ou quinto evento.",
        ),
        (
            "Há exatamente quatro eventos e cada um contém sua data sustentada.",
            _EvidenceInstruction(
                "Cada evidence.quote é uma frase literal completa, com offsets exatos.",
            ),
        ),
        _HISTORY_SOURCE,
        _generic_demo(
            _HISTORY_SOURCE,
            instruction="Organize quatro marcos da história brasileira em ordem cronológica.",
            input="",
            output=(
                "1. 1500 — chegada da expedição de Pedro Álvares Cabral.\n"
                "2. 1822 — declaração da independência do Brasil.\n"
                "3. 1889 — Proclamação da República.\n"
                "4. 1988 — promulgação da atual Constituição."
            ),
            quotes=(
                "Em 1500, a expedição de Pedro Álvares Cabral chegou ao território brasileiro.",
                _INDEPENDENCE_QUOTE,
                _REPUBLIC_QUOTE,
                _CONSTITUTION_QUOTE,
            ),
        ),
    ),
    "rewrite": _instruction_spec(
        "Reescrever um conteúdo com restrições claras, preservando integralmente o significado factual.",
        (
            "Selecione uma frase autossuficiente da fonte.",
            "Defina uma transformação verificável, como concisão, registro ou ordem sintática.",
            "Reescreva sem inserir explicações, causas ou atributos novos.",
            "Compare a versão final com a original para confirmar equivalência factual.",
        ),
        (
            "A resposta atende à restrição de estilo indicada.",
            _EvidenceInstruction(
                "Nenhum fato da reescrita deixa de ser sustentado pela evidência original.",
                "A reescrita preserva as informações do texto apresentado para reescrever.",
            ),
        ),
        _CAPITAL_SOURCE,
        _generic_demo(
            _CAPITAL_SOURCE,
            instruction="Reescreva a frase de forma mais concisa, preservando o sentido.",
            input=_CAPITAL_QUOTE,
            output="Brasília é a capital do Brasil.",
            quotes=(_CAPITAL_QUOTE,),
        ),
    ),
    "concept_explanation": _instruction_spec(
        "Explicar um conceito com definição, componentes e relação entre eles.",
        (
            "Escolha um conceito cujos componentes estejam explícitos.",
            "Identifique definição, partes e relação sem recorrer a conhecimento externo.",
            "Organize a explicação do geral para o específico.",
            _EvidenceInstruction(
                "Revise cada componente e termo técnico contra as evidências.",
                "Revise a precisão dos componentes e dos termos técnicos.",
            ),
        ),
        (
            "A explicação é autossuficiente e didática.",
            "Nenhum componente ou mecanismo foi inventado para completar a explicação.",
        ),
        _FEDERATION_SOURCE,
        _generic_demo(
            _FEDERATION_SOURCE,
            instruction="Explique como é composta a federação brasileira.",
            input="",
            output=(
                "A federação brasileira é composta pela União, pelos estados, pelo "
                "Distrito Federal e pelos municípios."
            ),
            quotes=(_FEDERATION_QUOTE,),
        ),
    ),
    "structured_extraction": _instruction_spec(
        "Extrair dados em uma estrutura compacta, estável e declarada.",
        (
            "Escolha campos simples com valores explícitos.",
            "Defina nomes de campos naturais em português.",
            "Extraia os valores sem normalizações que alterem o conteúdo factual.",
            "Use uma única linha com pares Campo = valor separados por ponto e vírgula e exija explicitamente esse formato na instrução.",
            "Não solicite JSON, YAML, código, comentários, quebras de linha ou outra estrutura aninhada.",
        ),
        (
            "A saída contém somente a estrutura pedida.",
            _EvidenceInstruction(
                "Cada valor possui evidência e não há campos adicionais.",
                "O JSON contém exatamente os campos solicitados.",
            ),
            "Cada par contém exatamente um sinal de igual e pares consecutivos são separados por ;.",
        ),
        _CAPITAL_SOURCE,
        _generic_demo(
            _CAPITAL_SOURCE,
            instruction="Extraia as capitais no formato Campo = valor, separando os pares com ponto e vírgula.",
            input="",
            output="Capital atual = Brasília; Primeira capital = Salvador",
            quotes=(_CAPITAL_QUOTE, _SALVADOR_QUOTE),
        ),
    ),
    "fact_checking": _instruction_spec(
        _EvidenceInstruction(
            "Verificar uma afirmação factual usando evidência direta e apresentar uma conclusão clara.",
            "Verificar uma afirmação factual e apresentar uma conclusão clara.",
        ),
        (
            "Selecione uma afirmação que possa ser confirmada ou refutada diretamente.",
            "Localize o trecho decisivo antes de formular a tarefa.",
            "Compare sujeito, relação, valor e qualificadores da afirmação.",
            "Dê o veredito e uma justificativa curta sem mencionar a fonte oculta.",
        ),
        (
            _EvidenceInstruction(
                "O veredito corresponde ao conteúdo da evidência.",
                "O veredito responde diretamente à afirmação apresentada.",
            ),
            "A justificativa não acrescenta fatos nem usa rótulos em outro idioma.",
        ),
        _CAPITAL_SOURCE,
        _generic_demo(
            _CAPITAL_SOURCE,
            instruction="Verifique a afirmação apresentada.",
            input="Brasília é a capital federal do Brasil.",
            output="Verdadeiro: Brasília é a capital federal do Brasil.",
            quotes=(_CAPITAL_QUOTE,),
        ),
    ),
    "taxonomy": _instruction_spec(
        "Organizar entidades em categorias coerentes e sustentadas pela fonte.",
        (
            "Escolha entidades que compartilhem uma dimensão classificatória.",
            "Defina categorias mutuamente compreensíveis e no mesmo nível de abstração.",
            "Associe cada entidade a uma categoria usando apenas propriedades explícitas.",
            _EvidenceInstruction(
                "Apresente a taxonomia em português e evidencie todas as associações.",
                "Apresente a taxonomia em português, com categorias e itens claramente associados.",
            ),
        ),
        (
            "Nenhuma entidade aparece em categoria sem suporte.",
            "Os nomes das categorias e entidades são naturais em português.",
        ),
        _CULTURE_SOURCE,
        _generic_demo(
            _CULTURE_SOURCE,
            instruction="Organize samba, frevo e carimbó por tipo e associação regional explícita.",
            input="",
            output=(
                "Gênero musical brasileiro: samba\n"
                "Manifestação de Pernambuco: frevo\n"
                "Tradição musical do Pará: carimbó"
            ),
            quotes=(
                "O samba é reconhecido como um gênero musical brasileiro.",
                "O frevo é uma manifestação cultural associada a Pernambuco.",
                "O carimbó é uma tradição musical do Pará.",
            ),
        ),
    ),
    "short_answer": _instruction_spec(
        "Criar uma pergunta factual cuja resposta correta seja curta e inequívoca.",
        (
            "Escolha primeiro um nome, número ou expressão curta presente na fonte.",
            _EvidenceInstruction(
                "Formule uma pergunta que aponte unicamente para esse span.",
                "Formule uma pergunta que tenha uma única resposta curta.",
            ),
            "Remova pistas desnecessárias e ambiguidades.",
            _EvidenceInstruction(
                "Responda sem explicação adicional e forneça a evidência correspondente.",
                "Responda sem explicação adicional.",
            ),
        ),
        (
            "A resposta é curta, direta e suficiente.",
            _EvidenceInstruction(
                "O span de evidência contém literalmente a resposta.",
            ),
        ),
        _CAPITAL_SOURCE,
        _generic_demo(
            _CAPITAL_SOURCE,
            instruction="Qual foi a primeira capital do Brasil?",
            input="",
            output="Salvador.",
            quotes=(_SALVADOR_QUOTE,),
        ),
    ),
    "didactic_explanation": _instruction_spec(
        "Criar uma explicação pedagógica adequada à dificuldade solicitada e integralmente fundamentada.",
        (
            "Identifique o conceito central e os conhecimentos mínimos necessários.",
            "Ordene os componentes do simples para o composto.",
            "Use linguagem clara e conexões explicitamente sustentadas.",
            "Finalize a explicação sem prometer etapas ou exemplos que não serão entregues.",
        ),
        (
            "A resposta está completa e não termina em introdução ou dois-pontos.",
            _EvidenceInstruction(
                "Todos os componentes técnicos possuem evidência.",
            ),
        ),
        _FEDERATION_SOURCE,
        _generic_demo(
            _FEDERATION_SOURCE,
            instruction="Explique de forma introdutória quais entes compõem a federação brasileira.",
            input="",
            output=(
                "A federação brasileira reúne quatro tipos de entes: a União, os "
                "estados, o Distrito Federal e os municípios."
            ),
            quotes=(_FEDERATION_QUOTE,),
        ),
    ),
    "reasoning": _instruction_spec(
        "Criar uma tarefa não trivial com raciocínio conciso, verificável e totalmente sustentado.",
        (
            "Escolha uma conclusão que exija combinar ou ordenar pelo menos dois fatos.",
            "Prefira uma conclusão qualitativa, como ordem, compatibilidade ou relação; não peça intervalos, somas ou outros resultados numéricos derivados.",
            "Resolva a tarefa internamente e elimine qualquer passo dependente de conhecimento externo.",
            _EvidenceInstruction(
                "Registre evidence com section_id, start, end e quote para todos os fatos usados.",
            ),
            "No output, escreva um único bloco <think> com os passos necessários e depois a resposta final autossuficiente.",
        ),
        (
            "O bloco usa exatamente <think>, linha própria de fechamento e uma linha em branco.",
            _EvidenceInstruction(
                "Todo número da saída aparece literalmente em evidence.quote; não serialize resultados de cálculos.",
            ),
            _EvidenceInstruction(
                "As evidências estão completas e sustentam tanto os passos quanto a resposta final.",
                "Os passos da justificativa conduzem à resposta final.",
            ),
        ),
        _HISTORY_SOURCE,
        _generic_demo(
            _HISTORY_SOURCE,
            instruction="Qual ocorreu primeiro: a independência do Brasil ou a Proclamação da República?",
            input="",
            output=(
                "<think>\n"
                "A independência está datada em 1822, enquanto a Proclamação da "
                "República está datada em 1889. Portanto, a independência ocorreu antes.\n"
                "</think>\n\n"
                "A independência do Brasil ocorreu primeiro."
            ),
            quotes=(_INDEPENDENCE_QUOTE, _REPUBLIC_QUOTE),
        ),
    ),
    "multiple_choice_exact": _instruction_spec(
        "Criar quatro alternativas factuais A–D, com uma única opção que satisfaça uma relação concreta.",
        (
            "Defina primeiro a relação perguntada e identifique a resposta correta.",
            _EvidenceInstruction(
                "Selecione quatro entidades reais, cada uma como span literal de sua própria evidência.",
                "Selecione quatro entidades reais da mesma categoria.",
            ),
            "Confirme que somente uma entidade satisfaz a relação e marque apenas ela com is_correct=true.",
            "Monte labels A–D em ordem e use somente a letra correta em answer.",
        ),
        (
            _EvidenceInstruction(
                "As quatro alternativas são únicas, verdadeiras isoladamente e possuem evidência.",
                "As quatro alternativas são únicas e verdadeiras isoladamente.",
            ),
            "answer é exatamente A, B, C ou D, sem pontuação ou explicação.",
        ),
        _CAPITAL_SOURCE,
        {
            "applicable": True,
            "system": _DEMO_SYSTEM,
            "risk": "low",
            "question": "Qual cidade é a atual capital federal do Brasil?",
            "choices": [
                _demo_choice(
                    _CAPITAL_SOURCE, "A", "Brasília", correct=True, quote=_CAPITAL_QUOTE
                ),
                _demo_choice(
                    _CAPITAL_SOURCE, "B", "Salvador", correct=False, quote=_SALVADOR_QUOTE
                ),
                _demo_choice(
                    _CAPITAL_SOURCE, "C", "Rio de Janeiro", correct=False, quote=_RIO_QUOTE
                ),
                _demo_choice(
                    _CAPITAL_SOURCE, "D", "Manaus", correct=False, quote=_MANAUS_QUOTE
                ),
            ],
            "answer": "A",
        },
    ),
    "binary_qa_exact": _instruction_spec(
        "Criar uma passagem visível e uma pergunta binária respondida exatamente com Sim ou Não.",
        (
            "Selecione uma passagem literal que contenha o fato decisivo.",
            "Formule uma pergunta verificável apenas com essa passagem.",
            "Determine se a relação perguntada está afirmada ou negada.",
            _EvidenceInstruction(
                "Copie a passagem com offsets exatos e serialize somente Sim ou Não em answer.",
                "Inclua a passagem como texto simples e serialize somente Sim ou Não em answer.",
            ),
        ),
        (
            "A passagem ficará visível ao usuário e contém suporte suficiente.",
            "answer possui capitalização exata e nenhum caractere adicional.",
        ),
        _CAPITAL_SOURCE,
        {
            "applicable": True,
            "system": _DEMO_SYSTEM,
            "risk": "low",
            "passage": _demo_evidence(_CAPITAL_SOURCE, _CAPITAL_QUOTE),
            "question": "Brasília é a capital federal do Brasil?",
            "answer": "Sim",
        },
    ),
    "textual_entailment": _instruction_spec(
        "Criar uma premissa visível e uma hipótese controlada para classificar sua relação lógica.",
        (
            "Copie uma premissa literal e identifique exatamente o que ela implica.",
            "Construa uma hipótese implicada, contradita ou não decidida pela premissa.",
            "Teste as três classes antes de selecionar uma.",
            _EvidenceInstruction(
                "Forneça evidência completa e use somente Implicação, Contradição ou Nenhuma.",
                "Use somente Implicação, Contradição ou Nenhuma em answer.",
            ),
        ),
        (
            "Uma hipótese falsa permanece apenas como estímulo do usuário.",
            "Hipótese idêntica à premissa recebe necessariamente Implicação.",
        ),
        _CAPITAL_SOURCE,
        {
            "applicable": True,
            "system": _DEMO_SYSTEM,
            "risk": "low",
            "premise": _demo_evidence(_CAPITAL_SOURCE, _CAPITAL_QUOTE),
            "hypothesis": _CAPITAL_QUOTE,
            "answer": "Implicação",
            "evidence": [_demo_evidence(_CAPITAL_SOURCE, _CAPITAL_QUOTE)],
        },
    ),
    "semantic_similarity": _instruction_spec(
        "Avaliar duas sentenças pela rubrica semântica de 1 a 5.",
        (
            _EvidenceInstruction(
                "Selecione duas sentenças literais com evidências separadas.",
                "Selecione duas sentenças para comparar.",
            ),
            "Compare tema, fatos compartilhados e diferenças relevantes.",
            "Aplique a rubrica inteira, sem usar apenas sobreposição lexical.",
            "Copie as sentenças exatamente e serialize somente o número escolhido.",
        ),
        (
            _EvidenceInstruction(
                "Cada sentença aparece literalmente em sua evidência.",
            ),
            "Sentenças idênticas recebem 5; answer é somente 1, 2, 3, 4 ou 5.",
        ),
        _CAPITAL_SOURCE,
        {
            "applicable": True,
            "system": _DEMO_SYSTEM,
            "risk": "low",
            "sentence_1": _CAPITAL_QUOTE,
            "sentence_2": _CAPITAL_QUOTE,
            "answer": "5",
            "sentence_1_evidence": [_demo_evidence(_CAPITAL_SOURCE, _CAPITAL_QUOTE)],
            "sentence_2_evidence": [_demo_evidence(_CAPITAL_SOURCE, _CAPITAL_QUOTE)],
        },
    ),
    "extractive_qa": _instruction_spec(
        "Criar uma pergunta respondida por um span literal, contíguo e não vazio da passagem visível.",
        (
            "Escolha primeiro um span curto que será a resposta.",
            "Selecione uma passagem literal que contenha esse span sem modificações.",
            "Formule uma pergunta cuja resposta seja exatamente o span escolhido.",
            "Verifique caractere por caractere a condição answer in passage.quote.",
        ),
        (
            "A resposta não combina spans separados e não inclui explicação.",
            "passage possui section_id, start, end e quote corretos.",
        ),
        _CAPITAL_SOURCE,
        {
            "applicable": True,
            "system": _DEMO_SYSTEM,
            "risk": "low",
            "passage": _demo_evidence(_CAPITAL_SOURCE, _CAPITAL_QUOTE),
            "question": "Qual cidade é a capital federal do Brasil?",
            "answer": "Brasília",
        },
    ),
    "causal_multiple_choice": _instruction_spec(
        "Criar quatro alternativas A–D para uma relação causal explicitamente afirmada.",
        (
            _EvidenceInstruction(
                "Antes de criar a pergunta, procure literalmente em source_excerpt uma frase com porque, devido, em razão, em consequência, por isso, causou, provocou, resultou, levou, permitiu, contribuiu ou decorreu.",
                "Localize na fonte uma relação explícita de causa e efeito.",
            ),
            "Se nenhuma frase contiver um desses marcadores, retorne applicable=false; depois de, após, quando e em seguida nunca bastam.",
            _EvidenceInstruction(
                "Copie essa frase inteira em causal_evidence e identifique nela a causa e o efeito exatos.",
                "Identifique a causa e o efeito exatos.",
            ),
            _EvidenceInstruction(
                "Copie choice.text diretamente como substring contígua de choice.evidence.quote, sem trocar voz verbal, artigos ou preposições.",
            ),
            "Escolha a alternativa correta e três fatos reais sem a relação causal perguntada.",
            _EvidenceInstruction(
                "Evidencie cada opção, inclua causal_evidence e serialize somente a letra.",
                "Serialize somente a letra correta em answer.",
            ),
        ),
        (
            _EvidenceInstruction(
                "causal_evidence contém literalmente um marcador causal permitido e o texto da alternativa correta.",
                "A alternativa correta identifica a causa ou o efeito pedido.",
            ),
            "A pergunta não transforma depois de, após, quando ou em seguida em causalidade.",
            _EvidenceInstruction(
                "Para cada opção, o teste literal choice.text in choice.evidence[0].quote resulta verdadeiro.",
            ),
            "Há exatamente uma opção correta e answer é somente A, B, C ou D.",
        ),
        _CAUSAL_SOURCE,
        {
            "applicable": True,
            "system": _DEMO_SYSTEM,
            "risk": "low",
            "question": "Qual resultado foi explicitamente causado pela transferência da capital para Brasília?",
            "choices": [
                _demo_choice(
                    _CAUSAL_SOURCE,
                    "A",
                    "interiorização administrativa",
                    correct=True,
                    quote="A transferência da capital para Brasília levou à interiorização administrativa.",
                ),
                _demo_choice(
                    _CAUSAL_SOURCE,
                    "B",
                    "direitos civis",
                    correct=False,
                    quote="A Constituição de 1988 ampliou direitos civis.",
                ),
                _demo_choice(
                    _CAUSAL_SOURCE,
                    "C",
                    "abolição da escravidão",
                    correct=False,
                    quote="A abolição da escravidão ocorreu em 1888.",
                ),
                _demo_choice(
                    _CAUSAL_SOURCE,
                    "D",
                    "Proclamação da República",
                    correct=False,
                    quote="A Proclamação da República ocorreu em 1889.",
                ),
            ],
            "answer": "A",
            "causal_evidence": [
                _demo_evidence(
                    _CAUSAL_SOURCE,
                    "A transferência da capital para Brasília levou à interiorização administrativa.",
                )
            ],
        },
    ),
    "brazilian_cultural_choice": _instruction_spec(
        "Criar cinco alternativas A–E sobre conteúdo inequivocamente brasileiro e uma relação concreta.",
        (
            "Confirme que a fonte trata do Brasil, não apenas que está escrita em português.",
            "Defina uma relação cultural, histórica, geográfica ou cívica com resposta única.",
            _EvidenceInstruction(
                "Selecione cinco opções reais como spans literais e evidencie cada uma.",
                "Selecione cinco opções reais da mesma categoria.",
            ),
            _EvidenceInstruction(
                "Inclua brazilian_evidence cujo quote contenha literalmente Brasil, brasileiro ou outro marcador brasileiro inequívoco; amplie o span se necessário.",
            ),
            "Marque uma única correta e serialize somente a letra.",
        ),
        (
            "Todas as opções são fatos sustentados e apenas uma responde ao alvo nomeado.",
            _EvidenceInstruction(
                "brazilian_evidence contém no próprio quote um marcador explícito de brasilidade.",
                "A pergunta trata de um aspecto identificável da cultura brasileira.",
            ),
            "Há labels A–E e answer contém somente uma dessas letras.",
        ),
        _BRAZILIAN_CULTURE_SOURCE,
        {
            "applicable": True,
            "system": _DEMO_SYSTEM,
            "risk": "low",
            "question": "Qual manifestação é reconhecida como símbolo nacional do Brasil?",
            "choices": [
                _demo_choice(
                    _BRAZILIAN_CULTURE_SOURCE,
                    "A",
                    "samba",
                    correct=True,
                    quote="No Brasil, o samba é reconhecido como símbolo nacional.",
                ),
                _demo_choice(
                    _BRAZILIAN_CULTURE_SOURCE,
                    "B",
                    "frevo",
                    correct=False,
                    quote="O frevo tem forte associação com Pernambuco.",
                ),
                _demo_choice(
                    _BRAZILIAN_CULTURE_SOURCE,
                    "C",
                    "carimbó",
                    correct=False,
                    quote="O carimbó é tradicional no Pará.",
                ),
                _demo_choice(
                    _BRAZILIAN_CULTURE_SOURCE,
                    "D",
                    "fandango",
                    correct=False,
                    quote="O fandango está presente no litoral do Paraná.",
                ),
                _demo_choice(
                    _BRAZILIAN_CULTURE_SOURCE,
                    "E",
                    "maracatu",
                    correct=False,
                    quote="O maracatu possui raízes históricas em Pernambuco.",
                ),
            ],
            "answer": "A",
            "brazilian_evidence": [
                _demo_evidence(
                    _BRAZILIAN_CULTURE_SOURCE,
                    "No Brasil, o samba é reconhecido como símbolo nacional.",
                )
            ],
        },
    ),
    "fact_verification_exact": _instruction_spec(
        "Criar um contexto visível e uma afirmação para classificação exata em Verdadeiro, Falso ou Nenhum.",
        (
            "Copie um contexto literal com informação suficiente.",
            "Formule uma afirmação implicada, contradita ou não decidida pelo contexto.",
            "Teste explicitamente as três relações sem usar conhecimento externo.",
            "Serialize somente o rótulo exato correspondente.",
        ),
        (
            "Afirmação idêntica ao contexto recebe Verdadeiro.",
            "answer é exatamente Verdadeiro, Falso ou Nenhum.",
        ),
        _CAPITAL_SOURCE,
        {
            "applicable": True,
            "system": _DEMO_SYSTEM,
            "risk": "low",
            "context": _demo_evidence(_CAPITAL_SOURCE, _CAPITAL_QUOTE),
            "claim": _CAPITAL_QUOTE,
            "answer": "Verdadeiro",
        },
    ),
    "sentiment_exact": _instruction_spec(
        "Classificar a polaridade explicitamente expressa como positiva, neutra ou negativa.",
        (
            "Selecione um texto literal e procure linguagem avaliativa explícita.",
            "Diferencie polaridade expressa de emoção inferida apenas pelo assunto.",
            "Determine se sinais positivos e negativos coexistem ou estão ausentes.",
            _EvidenceInstruction(
                "Evidencie o texto e serialize somente o rótulo em minúsculas.",
                "Serialize somente o rótulo em minúsculas.",
            ),
        ),
        (
            "positiva ou negativa possui marcador avaliativo correspondente.",
            "answer é exatamente positiva, neutra ou negativa, sem pontuação.",
        ),
        _SENTIMENT_SOURCE,
        {
            "applicable": True,
            "system": _DEMO_SYSTEM,
            "risk": "low",
            "text": "A exposição recebeu avaliação excelente do público.",
            "answer": "positiva",
            "evidence": [
                _demo_evidence(
                    _SENTIMENT_SOURCE,
                    "A exposição recebeu avaliação excelente do público.",
                )
            ],
        },
    ),
    "intent_classification": _instruction_spec(
        "Criar uma solicitação natural e classificá-la em uma das 18 intenções permitidas.",
        (
            "Escolha primeiro a classe mais específica compatível com o tema sustentado.",
            "Redija uma solicitação original que contenha um sinal inequívoco dessa intenção.",
            "Compare com as outras 17 classes e use geral somente se nenhuma específica couber.",
            _EvidenceInstruction(
                "Associe evidência temática e serialize somente o rótulo exato.",
                "Serialize somente o rótulo exato em answer.",
            ),
        ),
        (
            "A solicitação expressa a ação correspondente à classe escolhida.",
            "answer corresponde exatamente a um item do enum, inclusive acentos e barras.",
        ),
        _CULTURE_SOURCE,
        {
            "applicable": True,
            "system": _DEMO_SYSTEM,
            "risk": "low",
            "utterance": "Toque uma música de samba.",
            "answer": "música",
            "evidence": [
                _demo_evidence(
                    _CULTURE_SOURCE,
                    "O samba é reconhecido como um gênero musical brasileiro.",
                )
            ],
        },
    ),
}

assert tuple(_LEGACY_TASK_INSTRUCTION_SPECS) == CANONICAL_TASK_NAMES

_TASK_INSTRUCTION_SPECS = {
    name: _current_instruction_spec(spec)
    for name, spec in _LEGACY_TASK_INSTRUCTION_SPECS.items()
}
TASK_INSTRUCTIONS = {
    name: _render_task_instruction(spec)
    for name, spec in _TASK_INSTRUCTION_SPECS.items()
}
LEGACY_TASK_INSTRUCTIONS = {
    name: _render_task_instruction(spec, require_evidence=True)
    for name, spec in _LEGACY_TASK_INSTRUCTION_SPECS.items()
}

assert tuple(TASK_INSTRUCTIONS) == CANONICAL_TASK_NAMES
CANONICAL_TASKS = CANONICAL_TASK_NAMES


JUDGE_SYSTEM_PROMPT = """
Avalie um candidato SFT usando somente as evidências fornecidas. Retorne apenas
JSON. Rejeite afirmações sem suporte, instruções vagas, tarefas triviais, saídas
malformadas e referências à fonte oculta.
""".strip()


JUDGE_CRITERIA = [
    "fundamentação factual",
    "instrução autossuficiente sem referência à fonte oculta",
    "qualidade da instrução",
    "qualidade da saída",
    "não trivialidade",
]


DOCTOR_SYSTEM_PROMPT = "Return JSON only."
DOCTOR_USER_PROMPT = 'Return {"ok": true}.'
