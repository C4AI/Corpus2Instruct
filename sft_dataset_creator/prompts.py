"""Prompts sent to generation and model smoke-test requests.

Edit this file to change model behavior. Keep instructions about the response
schema and evidence offsets unless the corresponding parsers are changed too.
"""

from sft_dataset_creator.task_contracts import CANONICAL_TASK_NAMES


DEFAULT_SFT_SYSTEM_PROMPT = "Você é um assistente prestativo, preciso e objetivo."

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
- Se a fonte não sustentar integralmente a task, retorne somente a variante
  applicable=false com reason="insufficient_source_support".
- Se a task for aplicável, retorne a variante applicable=true completa.
""".strip()

GENERATOR_SYSTEM_PROMPT = f"""
{_GENERATOR_SYSTEM_PROMPT_BASE}
- Não use <think> nem </think> em nenhum campo.
- Respostas exatas não podem conter espaços externos, pontuação, prefixos,
  explicações ou texto adicional.
""".strip()

REASONING_GENERATOR_SYSTEM_PROMPT = f"""
{_GENERATOR_SYSTEM_PROMPT_BASE}
- Esta é a única task que permite tags de raciocínio.
- output deve conter exatamente um bloco <think> com raciocínio conciso e
  verificável, seguido de uma resposta final autossuficiente.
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


TASK_INSTRUCTIONS = {
    "definition": "Crie uma tarefa de definição precisa, sustentada integralmente pela fonte.",
    "closed_qa": "Crie uma pergunta fechada não trivial com uma única resposta sustentada.",
    "summarization": "Crie uma tarefa de resumo focado que preserve os fatos importantes.",
    "information_extraction": "Crie uma extração de informações com estrutura solicitada explicitamente.",
    "comparison": "Crie uma comparação somente se a fonte sustentar claramente ambos os lados.",
    "classification": "Crie uma classificação cujo rótulo seja justificável pela fonte.",
    "timeline": (
        "Crie uma cronologia com exatamente quatro eventos datados, somente se houver "
        "suporte. Para cada evento, copie como evidence.quote uma frase completa e "
        "literal da seção, sem reticências, omissões, troca de aspas ou reescrita. "
        "Mantenha a saída em ordem cronológica e não acrescente outros eventos."
    ),
    "rewrite": "Crie uma reescrita com restrições claras e sem acrescentar fatos.",
    "concept_explanation": "Crie uma explicação conceitual didática e sustentada.",
    "structured_extraction": "Crie uma extração estruturada com saída compacta.",
    "fact_checking": "Crie uma verificação factual sustentada por evidência direta.",
    "taxonomy": "Crie uma taxonomia com categorias sustentadas pela fonte.",
    "short_answer": "Crie uma pergunta factual que exija uma resposta curta e direta.",
    "didactic_explanation": "Crie uma explicação pedagógica clara para a dificuldade solicitada.",
    "reasoning": (
        "Crie uma tarefa não trivial cujas etapas intermediárias e resposta final "
        "sejam integralmente sustentadas. Mantenha o raciocínio conciso e verificável."
    ),
    "multiple_choice_exact": (
        "Crie exatamente quatro alternativas A–D. Cada texto de alternativa deve "
        "ser um span contíguo copiado caractere por caractere de evidence.quote; "
        "prefira entidades ou expressões factuais curtas. Todas as quatro opções "
        "devem ser fatos ou entidades verdadeiros; somente uma deve satisfazer a "
        "relação perguntada. Pergunte uma relação concreta; é proibido perguntar "
        "genericamente 'qual alternativa/afirmação está correta'. Marque exatamente "
        "uma opção com is_correct=true e faça "
        "answer corresponder a ela. answer deve ser só a letra."
    ),
    "binary_qa_exact": (
        "Selecione uma passage literal visível e faça uma pergunta binária. "
        "answer deve ser exatamente Sim ou Não."
    ),
    "textual_entailment": (
        "Use uma premise literal visível e uma hypothesis controlada. answer deve "
        "ser exatamente Implicação, Contradição ou Nenhuma. Hipóteses falsas são "
        "estímulos do usuário, não afirmações factuais do assistente."
    ),
    "semantic_similarity": (
        "Copie cada sentença caractere por caractere de sua evidência separada e "
        "compare o significado, não a coincidência superficial de palavras. Atribua somente "
        "1, 2, 3, 4 ou 5: 1=diferentes; "
        "2=mesmo tema sem relação direta; 3=alguma sobreposição; 4=quase equivalentes "
        "com diferença relevante; 5=significado essencialmente equivalente. Se não "
        "houver duas sentenças adequadas, é válido usar a mesma sentença literal nos "
        "dois campos e responder 5; nunca parafraseie uma sentença que deveria ser literal."
    ),
    "extractive_qa": (
        "Selecione uma passage literal visível, faça uma pergunta e use como answer "
        "um span literal, contíguo e não vazio dessa passage, sem explicação. Verifique "
        "mentalmente a condição equivalente a `answer in passage.quote`. Prefira uma "
        "pergunta respondida por um único nome, número ou expressão curta; não junte "
        "dois spans separados."
    ),
    "causal_multiple_choice": (
        "Crie exatamente quatro alternativas A–D e uma relação causal explicitamente "
        "afirmada na causal_evidence. A evidência deve conter um marcador inequívoco "
        "como porque, devido, em razão, causou, provocou, resultou ou levou a. Palavras "
        "como depois, quando e em seguida indicam só cronologia e não bastam. Se não "
        "houver marcador causal inequívoco, use applicable=false. Cada "
        "alternativa deve ser um span factual contíguo copiado caractere por caractere "
        "de sua evidência própria. Os quatro spans precisam ser fatos verdadeiros, mas "
        "somente um deve ter a relação causal concreta perguntada; não pergunte apenas "
        "qual alternativa está correta. Marque exatamente uma opção "
        "com is_correct=true."
    ),
    "brazilian_cultural_choice": (
        "Crie exatamente cinco alternativas A–E sobre conteúdo efetivamente brasileiro "
        "de cultura, história, geografia, cidadania, serviços públicos, linguagem ou "
        "sociedade. Mera tradução para português não basta. Dê evidência a cada opção "
        "e copie o texto de cada opção como span contíguo literal dessa evidência. "
        "Todas as afirmações devem ser verdadeiras isoladamente; somente uma responde "
        "a uma relação brasileira concreta perguntada. É proibido perguntar apenas "
        "qual afirmação/alternativa está correta. Nomeie na pergunta um alvo concreto "
        "(por exemplo idioma, bioma, instituição, evento ou local) que somente uma "
        "opção identifique. Marque exatamente uma com is_correct=true."
    ),
    "fact_verification_exact": (
        "Selecione context literal visível e formule uma claim controlada. Responda "
        "Verdadeiro se implicada, Falso se contradita e Nenhum caso contrário."
    ),
    "sentiment_exact": (
        "Selecione texto literal cuja polaridade expressa possa ser classificada. "
        "answer deve ser exatamente positiva, neutra ou negativa em minúsculas. "
        "Não infira sentimento apenas pelo assunto: positiva/negativa exigem linguagem "
        "avaliativa explícita; uma descrição factual deve ser neutra."
    ),
    "intent_classification": (
        "Crie uma solicitação natural e classifique-a em exatamente uma classe do "
        "enum. Use estas correspondências: data/hora=consultar data ou hora; "
        "recomendação=pedir sugestão; entrega=rastrear pedido; áudio=ajustar som; "
        "calendário=agenda ou reunião; transporte=rota ou veículo; listas=manter lista; "
        "clima=previsão do tempo; IoT=controlar dispositivo; tocar/jogar=reproduzir ou "
        "jogar; culinária=receita; social=contato ou mensagem; email=correio eletrônico; "
        "perguntas e respostas=pergunta factual; alarme=despertador; notícias=noticiário; "
        "música=canção ou artista; geral=somente quando nenhuma classe específica couber. "
        "A solicitação deve ser original e ancorada no tema sustentado."
    ),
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
