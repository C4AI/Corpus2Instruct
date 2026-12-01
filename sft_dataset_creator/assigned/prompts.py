"""Generator prompts, task blocks and synthetic demonstrations for ``assigned-v1``.

The generator system prompt is shared by every task, so a document's 20-odd
requests keep an identical prefix (system message, then ``source_excerpt`` at
the start of the user JSON) for prompt caching. Task blocks and demonstrations
come after the excerpt.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from sft_dataset_creator.assigned.catalog import (
    CATALOG_NUMBERS,
    ENTAILMENT_LABELS,
    FACT_VERIFICATION_LABELS,
    INTENT_LABELS,
    SENTIMENT_LABELS,
    VARIANT_SPACES,
    stable_int,
)


DIRECT_GENERATOR_SYSTEM_PROMPT = """
Crie um único exemplo original de SFT em português brasileiro para a tarefa e a variante atribuídas. Use o conteúdo de source_excerpt como base factual. Trate o documento como material de leitura. Crie seus próprios enunciados e alternativas. Mantenha itens e demonstrações de benchmarks fora do exemplo. A instrução e a resposta devem fazer sentido para quem receber apenas a conversa exportada.

Quando a tarefa exigir leitura, inclua no campo visível a passagem, os dados ou a premissa necessários. Quando a pergunta for autocontida, identifique nela o assunto e os qualificadores necessários. Siga o formato de resposta indicado pelo contrato da tarefa. Na saída aberta, dê uma justificativa breve quando ela for pedida. Em escolhas e classificações, use o valor canônico previsto no schema.

Retorne apenas o objeto JSON solicitado. Para uma tarefa inviável com o material recebido, use a variante applicable=false e o motivo insufficient_source_support. Mantenha no envelope técnico os metadados da geração. Escreva os campos destinados ao aluno em linguagem natural.

O código monta a conversa final: acrescenta a mensagem de sistema do aluno, embaralha e rotula alternativas, calcula resultados numéricos e escreve a frase de formato da resposta. Não repita esse conteúdo nos campos. Não use tags de pensamento como <think>. Em dificuldade easy, peça um fato direto; em medium, combine dois elementos; em hard, exija atenção a qualificadores ou distratores próximos.
""".strip()

GENERATOR_SYSTEM_PROMPT = """
Crie um único exemplo original de SFT em português brasileiro para a tarefa e a variante atribuídas. Use o conteúdo de source_excerpt como base factual. Trate o documento como material de leitura. Crie seus próprios enunciados e alternativas. Mantenha itens e demonstrações de benchmarks fora do exemplo. A instrução e a resposta devem fazer sentido para quem receber apenas a conversa exportada.

Quando a tarefa exigir leitura, inclua no campo visível a passagem, os dados ou a premissa necessários. Quando a pergunta for autocontida, identifique nela o assunto e os qualificadores necessários. Siga o formato de resposta indicado pelo contrato da tarefa. Em escolhas e classificações, use o valor canônico previsto no schema.

Nas tarefas reasoning e numerical_reasoning, a conversa final exige um bloco de raciocínio seguido da resposta final. Em reasoning, desenvolva em justification uma explicação didática completa e verificável, passo a passo: explicite as premissas, as relações entre elas, cada inferência necessária e a conferência da conclusão. Use o orçamento de saída para aprofundar os passos que contribuam para a solução correta; não imponha um limite curto de palavras ou etapas. Não acrescente fatos não sustentados, repetições, divagações ou passos artificiais para alongar a resposta. Em numerical_reasoning, forneça os operandos e a operação: o código gera a derivação matemática e o resultado. Nas outras tarefas, respeite seus formatos sem blocos de raciocínio.

Retorne apenas o objeto JSON solicitado. Para uma tarefa inviável com o material recebido, use a variante applicable=false e o motivo insufficient_source_support. Mantenha no envelope técnico os metadados da geração. Escreva os campos destinados ao aluno em linguagem natural.

O código monta a conversa final: acrescenta a mensagem de sistema do aluno, embaralha e rotula alternativas, calcula resultados numéricos e escreve a frase de formato da resposta. Não repita esse conteúdo nos campos. Escreva justification e conclusion como texto limpo, sem tags: somente o código acrescenta exatamente um bloco <think>...</think> em reasoning e numerical_reasoning. Não use essas tags nos demais campos ou tarefas. Em dificuldade easy, peça uma aplicação direta das premissas; em medium, combine dois elementos; em hard, exija atenção a qualificadores, condições ou distratores próximos.
""".strip()

DEFAULT_STUDENT_SYSTEM_PROMPT = "Responda em português brasileiro."


@dataclass(frozen=True)
class TaskBlock:
    stimulus: str
    behavior: str
    fields: str


@dataclass(frozen=True)
class Demonstration:
    """A synthetic source and the envelope a generator should return for it.

    ``match`` is the variant under which the payload is valid; demonstrations
    are shown only for requests that agree on the task's shape keys.
    """

    source: str
    payload: dict[str, Any]
    match: dict[str, Any] = field(default_factory=dict)


TASK_BLOCKS: dict[str, TaskBlock] = {
    "definition": TaskBlock(
        stimulus="nenhum; a instrução é autocontida e nomeia a entidade.",
        behavior=(
            "Escolha uma entidade nomeada e a propriedade que a distingue. Peça uma definição "
            "curta. Evite trocar definição por uma lista de fatos incidentais."
        ),
        fields="instruction é o pedido ao aluno; output é a definição curta.",
    ),
    "closed_qa": TaskBlock(
        stimulus="a passagem, só na variante com passagem.",
        behavior=(
            "Faça uma pergunta com resposta factual curta. Nomeie assunto, local ou período "
            "quando necessários."
        ),
        fields="question é a pergunta; answer é a resposta curta, com até 30 palavras.",
    ),
    "summarization": TaskBlock(
        stimulus="o excerto a resumir, copiado em passage como texto simples.",
        behavior=(
            "Torne o excerto visível e defina o foco do resumo em instruction. Inclua fontes "
            "além de verbetes quando o documento permitir."
        ),
        fields="passage é o excerto; instruction é o pedido com o foco; output é o resumo.",
    ),
    "information_extraction": TaskBlock(
        stimulus="o conteúdo de onde os dados são extraídos, em passage.",
        behavior=(
            "Mostre o conteúdo e peça dados que aparecem nele. O código escreve no pedido as "
            "chaves e o formato e monta a resposta a partir de fields."
        ),
        fields=(
            "passage é o conteúdo; instruction diz o que extrair, sem descrever o formato; "
            "fields lista os pares key/value na ordem da resposta."
        ),
    ),
    "comparison": TaskBlock(
        stimulus="a passagem, quando o eixo depender de um recorte documental; senão, vazio.",
        behavior=(
            "Nomeie duas entidades e um eixo compartilhado. Forneça a passagem quando o eixo "
            "depender de um recorte documental."
        ),
        fields=(
            "entity_a e entity_b são as entidades, escritas como aparecem em instruction; axis "
            "é o eixo; instruction é o pedido; output é a comparação."
        ),
    ),
    "classification": TaskBlock(
        stimulus="o item a classificar, em item.",
        behavior=(
            "Exiba o item e rótulos mutuamente distinguíveis. Inclua classificações temáticas, "
            "por exemplo editorias quando houver notícia compatível."
        ),
        fields=(
            "item é o texto classificado; instruction é o pedido; labels são as categorias "
            "possíveis; answer é exatamente uma delas. O código embaralha as categorias."
        ),
    ),
    "timeline": TaskBlock(
        stimulus="a passagem com os eventos datados.",
        behavior=(
            "Escolha o número de eventos de acordo com o trecho, de dois a cinco. A passagem "
            "deve conter exatamente esses eventos datados."
        ),
        fields=(
            "event_count é a quantidade de eventos, que o código escreve no pedido; events "
            "lista date e event em ordem cronológica, com exatamente event_count itens."
        ),
    ),
    "rewrite": TaskBlock(
        stimulus="o texto original, em original.",
        behavior=(
            "Exiba o original e peça uma transformação observável. Preserve nomes, números e "
            "qualificadores."
        ),
        fields="original é o texto; instruction é o pedido de transformação; output é a reescrita.",
    ),
    "concept_explanation": TaskBlock(
        stimulus="nenhum; a instrução é autocontida.",
        behavior=(
            "Escolha um conceito para o qual existam componentes e uma relação descrita entre "
            "eles. Peça que o assistente explique a relação."
        ),
        fields="instruction é o pedido; output é a explicação.",
    ),
    "fact_checking": TaskBlock(
        stimulus="o contexto, quando o veredito depender da passagem; senão, vazio.",
        behavior=(
            "Apresente a afirmação e, quando o veredito depender da passagem, o contexto. O "
            "aluno responde com o veredito e uma justificativa curta."
        ),
        fields=(
            "context é o contexto visível ou vazio; claim é a afirmação; verdict é o veredito "
            "pedido; justification é a justificativa curta."
        ),
    ),
    "taxonomy": TaskBlock(
        stimulus="a lista de itens, que o código escreve no pedido.",
        behavior=(
            "Nomeie um único eixo, como região ou tipo. Liste os itens a organizar e mantenha "
            "as categorias no mesmo nível de abstração."
        ),
        fields=(
            "axis é o eixo, escrito para completar 'Organize os itens a seguir por ...'; items "
            "são os itens; categories atribui cada item a exatamente uma categoria."
        ),
    ),
    "didactic_explanation": TaskBlock(
        stimulus="nenhum; a instrução é autocontida.",
        behavior=(
            "Identifique o público na instrução e peça uma adaptação concreta, como explicar "
            "um mecanismo a um leitor iniciante."
        ),
        fields="audience é o público, escrito como aparece em instruction; output é a explicação.",
    ),
    "reasoning": TaskBlock(
        stimulus=(
            "os fatos necessários em context, quando o documento for local ou fictício; senão, "
            "vazio."
        ),
        behavior=(
            "Construa uma inferência sustentada pelas premissas disponíveis. Desenvolva todos os "
            "passos necessários, distinguindo condições necessárias e suficientes, exceções e "
            "qualificadores quando relevantes. Confira se a conclusão decorre das premissas. "
            "O código exibe obrigatoriamente justification em um bloco de raciocínio antes de "
            "conclusion. Números derivados pertencem a numerical_reasoning."
        ),
        fields=(
            "question é a pergunta; conclusion é a conclusão; justification é a justificativa "
            "didática detalhada, passo a passo, obrigatória em ambas as variantes. Ela deve "
            "explicar como as premissas levam à conclusão e conferir o resultado, sem limite "
            "artificial de extensão e sem repetir o mesmo argumento. Não escreva as tags nos campos."
        ),
    ),
    "multiple_choice_exact": TaskBlock(
        stimulus="nenhum além da pergunta e das opções.",
        behavior=(
            "Gere opções plausíveis e paralelas, com redação independente da posição, e marque "
            "uma como correta. Varie enunciados factuais e de aplicação."
        ),
        fields=(
            "question é o enunciado; options têm id estável, text e is_correct; "
            "correct_option_id repete o id marcado. O código embaralha as opções e calcula a "
            "letra."
        ),
    ),
    "binary_qa_exact": TaskBlock(
        stimulus="a passagem e a pergunta.",
        behavior=(
            "Gere casos afirmativos e negativos, inclusive com paráfrases. A negativa exige que "
            "o fato seja negado ou incompatível com a passagem."
        ),
        fields="passage é a passagem; question é a pergunta; answer é Sim ou Não.",
    ),
    "textual_entailment": TaskBlock(
        stimulus="a premissa e a hipótese.",
        behavior=(
            "Na binária, o aluno responde se a premissa implica a hipótese. Na ternária, "
            "distinga contradição de informação insuficiente. Evite repetir a premissa como "
            "hipótese; prefira paráfrases e contraexemplos próximos."
        ),
        fields="premise; hypothesis; relation é implicacao, contradicao ou neutra.",
    ),
    "semantic_similarity": TaskBlock(
        stimulus="as duas sentenças; o código acrescenta a rubrica de 1 a 5.",
        behavior=(
            "Escreva paráfrases originais ou pares relacionados com diferenças de detalhe. Evite "
            "pares idênticos."
        ),
        fields=(
            "sentence_1; sentence_2; score pela rubrica: 1, sentidos sem relação; 2, mesmo tema "
            "com sentidos diferentes; 3, sentidos próximos com diferenças importantes; 4, quase "
            "equivalentes, com diferença de detalhe; 5, mesmo sentido."
        ),
    ),
    "extractive_qa": TaskBlock(
        stimulus="uma passagem em texto simples.",
        behavior=(
            "A resposta é um trecho literal e contíguo da passagem. Se o trecho for 12,5%, "
            "preserve vírgula e símbolo."
        ),
        fields="passage; question; answer é uma substring exata de passage.",
    ),
    "causal_multiple_choice": TaskBlock(
        stimulus="nenhum além da pergunta e das quatro opções.",
        behavior=(
            "Use uma relação causal descrita no documento: identifique qual fato explica o "
            "outro. Uma sucessão cronológica, sozinha, é insuficiente. Peça causa ou efeito "
            "inequivocamente e use opções da mesma natureza."
        ),
        fields=(
            "question; direction é causa ou efeito; options com id, text e is_correct; "
            "correct_option_id."
        ),
    ),
    "brazilian_cultural_choice": TaskBlock(
        stimulus="nenhum além da pergunta e das opções.",
        behavior=(
            "Use cinco opções se o documento permitir; senão, quatro. Pergunte por uma relação "
            "identificável de lugar, época, expressão, obra ou prática brasileira. Evite "
            "superlativos e distinções culturais que admitem várias respostas. Mantenha as "
            "opções com extensão comparável."
        ),
        fields="question; options com id, text e is_correct; correct_option_id.",
    ),
    "fact_verification_exact": TaskBlock(
        stimulus="o contexto e a afirmação.",
        behavior=(
            "Use três estados: suportada (o contexto confirma), refutada (o contexto contradiz) "
            "e insuficiente (o contexto não permite decidir). O código mapeia o estado para os "
            "rótulos exibidos."
        ),
        fields="context; claim; state é suportada, refutada ou insuficiente.",
    ),
    "sentiment_exact": TaskBlock(
        stimulus="uma mensagem avaliativa ou genuinamente neutra.",
        behavior=(
            "Escreva uma mensagem natural, como um comentário ou uma avaliação relacionada ao "
            "documento. Evite fabricar opinião para preencher um domínio enciclopédico."
        ),
        fields="text é a mensagem; polarity é a classe.",
    ),
    "intent_classification": TaskBlock(
        stimulus="um pedido natural de usuário a um assistente.",
        behavior=(
            "Use pedidos naturais em português brasileiro e o enum do catálogo. Fronteiras: "
            "tocar/jogar executa uma reprodução de música, vídeo ou jogo; música pede informação "
            "ou opinião sobre música; áudio ajusta volume ou som; perguntas e respostas pede um "
            "fato geral; recomendação pede sugestão; entrega pede comida ou compra para "
            "entrega; geral cobre conversa que não cabe nas demais."
        ),
        fields=f"utterance é o pedido; scenario é um de: {'; '.join(INTENT_LABELS)}.",
    ),
    "numerical_reasoning": TaskBlock(
        stimulus="os valores e as unidades, no próprio enunciado.",
        behavior=(
            "Exiba os valores e unidades. Varie diferenças, proporções e variação percentual. "
            "O código produz a derivação matemática verificável em um bloco de raciocínio "
            "obrigatório e calcula o gabarito a partir de operation."
        ),
        fields=(
            "statement contém os dados e termina com a pergunta; operation traz operacao, "
            "valor_a, valor_b, unidade e casas_decimais. diferenca = valor_b - valor_a; "
            "proporcao = valor_a / valor_b × 100; variacao_percentual = (valor_b - valor_a) / "
            "valor_a × 100. Arredondamento meio para cima em casas_decimais. Os dois valores "
            "aparecem em statement, e o resultado não."
        ),
    ),
    "procedural_qa": TaskBlock(
        stimulus="o trecho do procedimento, se a resposta depender daquele manual; senão, vazio.",
        behavior=(
            "Peça etapas ordenadas e, quando houver, condição de início, exceção ou parada."
        ),
        fields="passage é o trecho ou vazio; question; answer descreve as etapas em ordem.",
    ),
}

SHAPE_KEYS: dict[str, tuple[str, ...]] = {
    "closed_qa": ("passagem",),
    "information_extraction": ("formato",),
    "rewrite": ("transformacao",),
    "multiple_choice_exact": ("opcoes",),
    "textual_entailment": ("modo",),
    "sentiment_exact": ("modo",),
    "numerical_reasoning": ("operacao",),
    "fact_checking": ("veredito",),
}


def _option(identifier: str, text: str, correct: bool = False) -> dict[str, Any]:
    return {"id": identifier, "text": text, "is_correct": correct}


def _payload(**fields: Any) -> dict[str, Any]:
    return {"applicable": True, "risk": "low", **fields}


DEMONSTRATIONS: dict[str, tuple[Demonstration, ...]] = {
    "definition": (
        Demonstration(
            "O cometa Veliz-3 é um cometa periódico descoberto em 1987 pelo observatório de "
            "Pico Alto. Sua órbita em torno do Sol dura 41 anos.",
            _payload(
                instruction="Defina o cometa Veliz-3 indicando o que o distingue de outros cometas.",
                output=(
                    "O Veliz-3 é um cometa periódico descoberto em 1987 pelo observatório de Pico "
                    "Alto, cuja órbita em torno do Sol dura 41 anos."
                ),
            ),
        ),
        Demonstration(
            "A moqueca de Ilha Clara é um prato de peixe cozido em panela de barro com leite de "
            "coco e azeite de dendê, servido aos domingos na vila de pescadores de Ilha Clara.",
            _payload(
                instruction="O que é a moqueca de Ilha Clara?",
                output=(
                    "É um prato de peixe cozido em panela de barro com leite de coco e azeite de "
                    "dendê, típico da vila de pescadores de Ilha Clara."
                ),
            ),
        ),
    ),
    "closed_qa": (
        Demonstration(
            "A Ponte do Arvoredo, inaugurada em 1934 em Vila Nova do Sul, foi a primeira ponte "
            "de concreto armado da região.",
            _payload(
                question="Em que ano foi inaugurada a Ponte do Arvoredo, em Vila Nova do Sul?",
                answer="Em 1934.",
            ),
            {"passagem": "sem"},
        ),
        Demonstration(
            "O Clube de Xadrez Torre Alta foi fundado por professores da escola municipal. Hoje, "
            "o clube reúne 48 sócios e promove um torneio aberto todo mês de agosto.",
            _payload(
                passage="Hoje, o clube reúne 48 sócios e promove um torneio aberto todo mês de agosto.",
                question="Em que mês acontece o torneio aberto do clube?",
                answer="Em agosto.",
            ),
            {"passagem": "com"},
        ),
    ),
    "summarization": (
        Demonstration(
            "A Unidade Básica de Saúde do bairro Jardim Aurora passou a abrir aos sábados, das "
            "8h às 12h. O horário extra atende vacinação e consultas de rotina. A medida foi "
            "adotada depois que a fila de espera ultrapassou três semanas.",
            _payload(
                passage=(
                    "A Unidade Básica de Saúde do bairro Jardim Aurora passou a abrir aos sábados, "
                    "das 8h às 12h. O horário extra atende vacinação e consultas de rotina. A "
                    "medida foi adotada depois que a fila de espera ultrapassou três semanas."
                ),
                instruction="Resuma a mudança no atendimento da unidade e o motivo dela.",
                output=(
                    "A unidade passou a abrir aos sábados pela manhã para vacinação e consultas, "
                    "porque a espera passava de três semanas."
                ),
            ),
            {"limite_palavras": 50},
        ),
        Demonstration(
            "A cooperativa Rede Campo lançou um aplicativo que reúne a previsão do tempo, os "
            "preços do dia e o calendário de coleta de leite. Os produtores registram a entrega "
            "pelo celular, mesmo sem sinal, e os dados são enviados quando a conexão volta.",
            _payload(
                passage=(
                    "A cooperativa Rede Campo lançou um aplicativo que reúne a previsão do tempo, "
                    "os preços do dia e o calendário de coleta de leite. Os produtores registram a "
                    "entrega pelo celular, mesmo sem sinal, e os dados são enviados quando a "
                    "conexão volta."
                ),
                instruction="Resuma o que o aplicativo oferece aos produtores.",
                output=(
                    "O aplicativo reúne previsão do tempo, preços e calendário de coleta, e "
                    "permite registrar entregas pelo celular mesmo sem sinal."
                ),
            ),
            {"limite_palavras": 0},
        ),
    ),
    "information_extraction": (
        Demonstration(
            "A 12ª Feira do Livro de Rio Claro do Norte acontece de 3 a 9 de maio, na Praça da "
            "Matriz, com entrada gratuita.",
            _payload(
                passage=(
                    "A 12ª Feira do Livro de Rio Claro do Norte acontece de 3 a 9 de maio, na "
                    "Praça da Matriz, com entrada gratuita."
                ),
                instruction="Extraia os dados principais da feira.",
                fields=[
                    {"key": "Evento", "value": "12ª Feira do Livro de Rio Claro do Norte"},
                    {"key": "Datas", "value": "3 a 9 de maio"},
                    {"key": "Local", "value": "Praça da Matriz"},
                    {"key": "Entrada", "value": "gratuita"},
                ],
            ),
            {"formato": "pares"},
        ),
        Demonstration(
            "A bicicleta elétrica Trilha 500 pesa 21 kg, tem autonomia de 60 km e custa R$ 6.900.",
            _payload(
                passage="A bicicleta elétrica Trilha 500 pesa 21 kg, tem autonomia de 60 km e custa R$ 6.900.",
                instruction="Extraia as especificações da bicicleta.",
                fields=[
                    {"key": "modelo", "value": "Trilha 500"},
                    {"key": "peso", "value": "21 kg"},
                    {"key": "autonomia", "value": "60 km"},
                    {"key": "preco", "value": "R$ 6.900"},
                ],
            ),
            {"formato": "objeto_json"},
        ),
    ),
    "comparison": (
        Demonstration(
            "Em Monte Verde, a linha 1 do metrô liga o centro ao aeroporto em 25 minutos, "
            "enquanto a linha 2 liga o centro à universidade em 18 minutos.",
            _payload(
                passage=(
                    "Em Monte Verde, a linha 1 do metrô liga o centro ao aeroporto em 25 minutos, "
                    "enquanto a linha 2 liga o centro à universidade em 18 minutos."
                ),
                entity_a="linha 1",
                entity_b="linha 2",
                axis="tempo de viagem a partir do centro",
                instruction="Compare a linha 1 e a linha 2 quanto ao tempo de viagem a partir do centro.",
                output=(
                    "A linha 2 é mais rápida: leva 18 minutos do centro à universidade, enquanto a "
                    "linha 1 leva 25 minutos do centro ao aeroporto."
                ),
            ),
        ),
        Demonstration(
            "O Sol é uma estrela e emite luz própria. A Lua não produz luz: ela reflete a luz "
            "que recebe do Sol.",
            _payload(
                passage="",
                entity_a="Sol",
                entity_b="Lua",
                axis="origem da luz",
                instruction="Compare o Sol e a Lua quanto à origem da luz que emitem ou refletem.",
                output=(
                    "O Sol, por ser uma estrela, produz luz própria. A Lua não produz luz: o que "
                    "vemos é a luz do Sol refletida em sua superfície."
                ),
            ),
        ),
    ),
    "classification": (
        Demonstration(
            "A prefeitura de Vale do Junco anunciou a reforma de três escolas municipais e a "
            "contratação de 40 professores para o próximo semestre.",
            _payload(
                item=(
                    "A prefeitura anunciou a reforma de três escolas municipais e a contratação de "
                    "40 professores para o próximo semestre."
                ),
                instruction="Em qual editoria esta notícia deve ser publicada?",
                labels=["Educação", "Esportes", "Economia", "Saúde"],
                answer="Educação",
            ),
        ),
        Demonstration(
            "Misture a farinha com os ovos, acrescente o leite aos poucos e leve ao forno por "
            "30 minutos.",
            _payload(
                item="Misture a farinha com os ovos, acrescente o leite aos poucos e leve ao forno por 30 minutos.",
                instruction="Classifique o gênero deste texto.",
                labels=["receita", "notícia", "poema", "carta pessoal"],
                answer="receita",
            ),
        ),
    ),
    "timeline": (
        Demonstration(
            "A biblioteca municipal de Santa Rita do Vale foi inaugurada em 1952. Em 1978, "
            "ganhou uma sala infantil, e em 2015 passou a emprestar livros digitais.",
            _payload(
                passage=(
                    "A biblioteca municipal de Santa Rita do Vale foi inaugurada em 1952. Em 1978, "
                    "ganhou uma sala infantil, e em 2015 passou a emprestar livros digitais."
                ),
                event_count=3,
                events=[
                    {"date": "1952", "event": "inauguração da biblioteca municipal"},
                    {"date": "1978", "event": "abertura da sala infantil"},
                    {"date": "2015", "event": "início do empréstimo de livros digitais"},
                ],
            ),
        ),
        Demonstration(
            "A fábrica de cerâmica Barro Fino exportou suas primeiras peças em 2009. Ela havia "
            "sido fundada em 1996 por três irmãos.",
            _payload(
                passage=(
                    "A fábrica de cerâmica Barro Fino exportou suas primeiras peças em 2009. Ela "
                    "havia sido fundada em 1996 por três irmãos."
                ),
                event_count=2,
                events=[
                    {"date": "1996", "event": "fundação da fábrica por três irmãos"},
                    {"date": "2009", "event": "primeira exportação de peças"},
                ],
            ),
        ),
    ),
    "rewrite": (
        Demonstration(
            "Informamos que, em virtude da manutenção programada da rede elétrica, o fornecimento "
            "de energia será interrompido na Rua das Acácias no dia 14, das 9h às 13h.",
            _payload(
                original=(
                    "Informamos que, em virtude da manutenção programada da rede elétrica, o "
                    "fornecimento de energia será interrompido na Rua das Acácias no dia 14, das "
                    "9h às 13h."
                ),
                instruction="Reescreva o aviso de forma mais curta, mantendo data, horário e local.",
                output="A Rua das Acácias ficará sem energia no dia 14, das 9h às 13h, por manutenção programada.",
            ),
            {"transformacao": "encurtar"},
        ),
        Demonstration(
            "Fala, galera! Amanhã o ensaio da banda começa mais cedo, às 18h, beleza?",
            _payload(
                original="Fala, galera! Amanhã o ensaio da banda começa mais cedo, às 18h, beleza?",
                instruction="Reescreva a mensagem em registro formal, preservando o horário.",
                output="Informamos que o ensaio da banda de amanhã começará mais cedo, às 18h.",
            ),
            {"transformacao": "registro"},
        ),
        Demonstration(
            "O parque estadual reabriu as trilhas após o período de chuvas, mas a visita à "
            "cachoeira continua proibida até a conclusão da nova passarela, prevista para março.",
            _payload(
                original=(
                    "O parque estadual reabriu as trilhas após o período de chuvas, mas a visita à "
                    "cachoeira continua proibida até a conclusão da nova passarela, prevista para "
                    "março."
                ),
                instruction="Reescreva o texto em exatamente duas frases.",
                output=(
                    "O parque estadual reabriu as trilhas depois do período de chuvas. A visita à "
                    "cachoeira segue proibida até a nova passarela ficar pronta, em março."
                ),
            ),
            {"transformacao": "duas_frases"},
        ),
    ),
    "concept_explanation": (
        Demonstration(
            "Em uma usina hidrelétrica, a água represada desce por tubulações e gira as turbinas; "
            "as turbinas acionam geradores, que convertem o movimento em energia elétrica.",
            _payload(
                instruction="Explique como a água, as turbinas e os geradores se relacionam em uma usina hidrelétrica.",
                output=(
                    "A água represada desce pelas tubulações e faz as turbinas girarem. Esse "
                    "movimento aciona os geradores, que o convertem em energia elétrica."
                ),
            ),
        ),
        Demonstration(
            "Nos juros compostos, os juros de cada período são somados ao saldo e passam a render "
            "juros nos períodos seguintes.",
            _payload(
                instruction="Explique a relação entre o saldo e os juros no regime de juros compostos.",
                output=(
                    "Os juros de cada período são incorporados ao saldo. O saldo maior passa a "
                    "render juros nos períodos seguintes, e por isso o crescimento se acelera."
                ),
            ),
        ),
    ),
    "fact_checking": (
        Demonstration(
            "O Festival de Inverno de Pedra Azul acontece todo mês de julho e reúne grupos de "
            "música instrumental.",
            _payload(
                context=(
                    "O Festival de Inverno de Pedra Azul acontece todo mês de julho e reúne grupos "
                    "de música instrumental."
                ),
                claim="O Festival de Inverno de Pedra Azul acontece em janeiro.",
                verdict="falsa",
                justification="O festival acontece todo mês de julho, não em janeiro.",
            ),
            {"veredito": "falsa"},
        ),
        Demonstration(
            "Ao nível do mar, sob pressão de uma atmosfera, a água entra em ebulição a 100 °C.",
            _payload(
                context="",
                claim="Ao nível do mar, a água ferve a 100 °C.",
                verdict="verdadeira",
                justification="Sob a pressão de uma atmosfera, a água entra em ebulição a 100 °C.",
            ),
            {"veredito": "verdadeira"},
        ),
    ),
    "taxonomy": (
        Demonstration(
            "Manaus e Belém ficam na Região Norte; Recife e Salvador, no Nordeste; Curitiba e "
            "Porto Alegre, no Sul.",
            _payload(
                axis="região do Brasil",
                items=["Manaus", "Recife", "Curitiba", "Belém", "Porto Alegre", "Salvador"],
                categories=[
                    {"name": "Norte", "items": ["Manaus", "Belém"]},
                    {"name": "Nordeste", "items": ["Recife", "Salvador"]},
                    {"name": "Sul", "items": ["Curitiba", "Porto Alegre"]},
                ],
            ),
        ),
        Demonstration(
            "Na orquestra da escola, violino e violoncelo formam as cordas; flauta e clarinete, "
            "os sopros; tambor e pandeiro, a percussão.",
            _payload(
                axis="família de instrumentos",
                items=["violino", "flauta", "tambor", "violoncelo", "clarinete", "pandeiro"],
                categories=[
                    {"name": "cordas", "items": ["violino", "violoncelo"]},
                    {"name": "sopros", "items": ["flauta", "clarinete"]},
                    {"name": "percussão", "items": ["tambor", "pandeiro"]},
                ],
            ),
        ),
    ),
    "didactic_explanation": (
        Demonstration(
            "A Lua é iluminada pelo Sol. Conforme ela gira em torno da Terra, vemos partes "
            "diferentes da face iluminada, o que produz as fases.",
            _payload(
                audience="uma criança de 8 anos",
                instruction="Explique para uma criança de 8 anos por que a Lua parece mudar de forma.",
                output=(
                    "A Lua não muda de verdade. O Sol ilumina metade dela, e, enquanto ela dá a "
                    "volta na Terra, a gente enxerga pedaços diferentes dessa parte iluminada."
                ),
            ),
        ),
        Demonstration(
            "No cartão de débito, o valor sai na hora da conta corrente. No crédito, o banco paga "
            "a compra e o cliente quita o total na fatura; o atraso gera juros.",
            _payload(
                audience="quem vai abrir a primeira conta bancária",
                instruction=(
                    "Explique a diferença entre débito e crédito no cartão para quem vai abrir a "
                    "primeira conta bancária."
                ),
                output=(
                    "No débito, o dinheiro sai na hora da sua conta. No crédito, o banco paga por "
                    "você e você quita tudo depois, na fatura; se atrasar, paga juros."
                ),
            ),
        ),
    ),
    "reasoning": (
        Demonstration(
            "Machado de Assis nasceu em 1839. Monteiro Lobato nasceu em 1882.",
            _payload(
                context="",
                question="Quem nasceu primeiro: Machado de Assis ou Monteiro Lobato?",
                conclusion="Machado de Assis nasceu primeiro.",
                justification=(
                    "1. Os dados identificam o ano de nascimento de cada pessoa: Machado de "
                    "Assis nasceu em 1839 e Monteiro Lobato nasceu em 1882.\n"
                    "2. Para decidir quem nasceu primeiro, comparamos esses anos na ordem "
                    "cronológica: o menor ano corresponde ao nascimento anterior.\n"
                    "3. Como 1839 é anterior a 1882, o nascimento de Machado de Assis ocorreu "
                    "antes do nascimento de Monteiro Lobato.\n"
                    "4. A conclusão usa os dois anos informados e a relação de anterioridade; "
                    "não depende de conhecer outros acontecimentos da vida dos autores."
                ),
            ),
            {"justificativa": "sim"},
        ),
        Demonstration(
            "Na escola Vila Esperança, todos os alunos com frequência acima de 75% podem "
            "participar da feira de ciências. Joana teve 80% de frequência.",
            _payload(
                context=(
                    "Na escola Vila Esperança, todos os alunos com frequência acima de 75% "
                    "podem participar da feira de ciências. Joana teve 80% de frequência."
                ),
                question="Joana pode participar da feira de ciências?",
                conclusion="Sim, Joana pode participar.",
                justification=(
                    "1. A regra estabelece uma condição suficiente: todo aluno cuja "
                    "frequência ultrapassa 75% pode participar da feira.\n"
                    "2. Joana apresenta 80% de frequência, segundo o contexto.\n"
                    "3. Como 80% é maior que 75%, Joana satisfaz a condição estabelecida.\n"
                    "4. Aplicando a regra ao caso de Joana, conclui-se que ela pode "
                    "participar. A conclusão respeita o limite estrito 'acima de', pois "
                    "80% não é igual nem inferior a 75%."
                ),
            ),
            {"justificativa": "nao"},
        ),
    ),
    "multiple_choice_exact": (
        Demonstration(
            "Marte é conhecido como planeta vermelho por causa do óxido de ferro em sua superfície.",
            _payload(
                question="Qual planeta do Sistema Solar tem superfície avermelhada por causa do óxido de ferro?",
                options=[
                    _option("venus", "Vênus"),
                    _option("marte", "Marte", True),
                    _option("jupiter", "Júpiter"),
                    _option("mercurio", "Mercúrio"),
                ],
                correct_option_id="marte",
            ),
            {"opcoes": 4, "resposta": "letra"},
        ),
        Demonstration(
            "Uma receita de biscoitos usa 3 ovos para cada 12 unidades.",
            _payload(
                question=(
                    "Uma receita usa 3 ovos para 12 biscoitos. Mantida a proporção, quantos ovos "
                    "são necessários para 36 biscoitos?"
                ),
                options=[
                    _option("seis", "6 ovos"),
                    _option("oito", "8 ovos"),
                    _option("doze", "12 ovos"),
                    _option("nove", "9 ovos", True),
                    _option("quatro", "4 ovos"),
                ],
                correct_option_id="nove",
            ),
            {"opcoes": 5, "resposta": "letra_ponto"},
        ),
    ),
    "binary_qa_exact": (
        Demonstration(
            "O mercado municipal de Lagoa Seca funciona de terça a domingo; às segundas-feiras, "
            "fica fechado para limpeza.",
            _payload(
                passage=(
                    "O mercado municipal de Lagoa Seca funciona de terça a domingo; às "
                    "segundas-feiras, fica fechado para limpeza."
                ),
                question="O mercado abre aos sábados?",
                answer="Sim",
            ),
            {"resposta": "Sim"},
        ),
        Demonstration(
            "A trilha do Morro Branco tem 6 km e é recomendada apenas para quem tem experiência, "
            "por causa dos trechos de escalada.",
            _payload(
                passage=(
                    "A trilha do Morro Branco tem 6 km e é recomendada apenas para quem tem "
                    "experiência, por causa dos trechos de escalada."
                ),
                question="A trilha do Morro Branco é indicada para iniciantes?",
                answer="Não",
            ),
            {"resposta": "Não"},
        ),
    ),
    "textual_entailment": (
        Demonstration(
            "A padaria Trigo Bom abre às 6h e fecha às 20h, inclusive aos domingos.",
            _payload(
                premise="A padaria Trigo Bom abre às 6h e fecha às 20h, inclusive aos domingos.",
                hypothesis="A padaria funciona aos domingos.",
                relation="implicacao",
            ),
            {"modo": "binaria", "alvo": "implicacao"},
        ),
        Demonstration(
            "O time sub-17 de Vila Rica venceu o campeonato estadual de futsal.",
            _payload(
                premise="O time sub-17 de Vila Rica venceu o campeonato estadual de futsal.",
                hypothesis="O técnico do time sub-17 é ex-jogador profissional.",
                relation="neutra",
            ),
            {"modo": "ternaria", "alvo": "neutra"},
        ),
        Demonstration(
            "A exposição de fotografia fica em cartaz até 30 de setembro.",
            _payload(
                premise="A exposição de fotografia fica em cartaz até 30 de setembro.",
                hypothesis="A exposição foi encerrada em agosto.",
                relation="contradicao",
            ),
            {"modo": "ternaria", "alvo": "contradicao"},
        ),
    ),
    "semantic_similarity": (
        Demonstration(
            "O museu abre de terça a domingo, das 10h às 18h.",
            _payload(
                sentence_1="O museu abre de terça a domingo, das 10h às 18h.",
                sentence_2="De terça a domingo, o museu funciona das 10h às 17h.",
                score=4,
            ),
            {"nota": 4},
        ),
        Demonstration(
            "O rio Tapuru nasce na serra e deságua no oceano. A pesca no rio é proibida durante "
            "a piracema.",
            _payload(
                sentence_1="O rio Tapuru nasce na serra e deságua no oceano.",
                sentence_2="A pesca no rio Tapuru é proibida durante a piracema.",
                score=2,
            ),
            {"nota": 2},
        ),
        Demonstration(
            "A reunião do conselho foi adiada para quinta-feira.",
            _payload(
                sentence_1="A reunião do conselho foi adiada para quinta-feira.",
                sentence_2="Transferiram o encontro do conselho para a quinta.",
                score=5,
            ),
            {"nota": 5},
        ),
    ),
    "extractive_qa": (
        Demonstration(
            "Em 2023, a taxa de reciclagem do município chegou a 12,5%, contra 9,8% no ano anterior.",
            _payload(
                passage="Em 2023, a taxa de reciclagem do município chegou a 12,5%, contra 9,8% no ano anterior.",
                question="Qual foi a taxa de reciclagem do município em 2023?",
                answer="12,5%",
            ),
        ),
        Demonstration(
            "O Teatro Lumiar, em estilo art déco, foi projetado pela arquiteta Helena Duarte e "
            "reaberto após restauração em 2019.",
            _payload(
                passage=(
                    "O Teatro Lumiar, em estilo art déco, foi projetado pela arquiteta Helena "
                    "Duarte e reaberto após restauração em 2019."
                ),
                question="Quem projetou o Teatro Lumiar?",
                answer="a arquiteta Helena Duarte",
            ),
        ),
    ),
    "causal_multiple_choice": (
        Demonstration(
            "Quanto mais quente a água, menos oxigênio ela consegue manter dissolvido; por isso, "
            "rios aquecidos podem causar a morte de peixes.",
            _payload(
                question="Que efeito o aumento da temperatura da água tem sobre o oxigênio dissolvido nela?",
                direction="efeito",
                options=[
                    _option("aumenta", "A quantidade de oxigênio dissolvido aumenta."),
                    _option("mantem", "A quantidade de oxigênio dissolvido não se altera."),
                    _option("diminui", "A quantidade de oxigênio dissolvido diminui.", True),
                    _option("oscila", "A quantidade de oxigênio dissolvido passa a oscilar."),
                ],
                correct_option_id="diminui",
            ),
            {"pergunta": "efeito", "resposta": "letra"},
        ),
        Demonstration(
            "Em 1904, a lei que tornou obrigatória a vacinação contra a varíola provocou a "
            "Revolta da Vacina no Rio de Janeiro.",
            _payload(
                question="Qual medida provocou a Revolta da Vacina, no Rio de Janeiro, em 1904?",
                direction="causa",
                options=[
                    _option("tarifa", "o aumento das tarifas dos bondes"),
                    _option("vacina", "a obrigatoriedade da vacinação contra a varíola", True),
                    _option("imposto", "a criação de um imposto sobre o café"),
                    _option("recrutamento", "o recrutamento obrigatório para a Marinha"),
                ],
                correct_option_id="vacina",
            ),
            {"pergunta": "causa", "resposta": "letra_ponto"},
        ),
    ),
    "brazilian_cultural_choice": (
        Demonstration(
            "O frevo, ritmo e dança marcados por pequenas sombrinhas coloridas, surgiu em Recife, "
            "em Pernambuco.",
            _payload(
                question="Em qual estado surgiu o frevo, ritmo e dança das pequenas sombrinhas coloridas?",
                options=[
                    _option("ba", "Bahia"),
                    _option("pa", "Pará"),
                    _option("ma", "Maranhão"),
                    _option("pe", "Pernambuco", True),
                    _option("rs", "Rio Grande do Sul"),
                ],
                correct_option_id="pe",
            ),
            {"resposta": "letra"},
        ),
        Demonstration(
            "Vidas Secas, romance de Graciliano Ramos publicado em 1938, acompanha uma família de "
            "retirantes no sertão.",
            _payload(
                question="Quem escreveu Vidas Secas, romance de 1938 sobre uma família de retirantes?",
                options=[
                    _option("graciliano", "Graciliano Ramos", True),
                    _option("jorge", "Jorge Amado"),
                    _option("jose", "José Lins do Rego"),
                    _option("rachel", "Rachel de Queiroz"),
                    _option("erico", "Erico Verissimo"),
                ],
                correct_option_id="graciliano",
            ),
            {"resposta": "letra_ponto"},
        ),
    ),
    "fact_verification_exact": (
        Demonstration(
            "A Escola Estadual Monte Claro oferece aulas de robótica às terças e quintas, no contraturno.",
            _payload(
                context="A Escola Estadual Monte Claro oferece aulas de robótica às terças e quintas, no contraturno.",
                claim="A escola oferece robótica duas vezes por semana.",
                state="suportada",
            ),
            {"estado": "suportada", "rotulos": "sim_nao_nenhuma"},
        ),
        Demonstration(
            "O ônibus da linha 210 sai do terminal a cada 20 minutos, das 5h à meia-noite.",
            _payload(
                context="O ônibus da linha 210 sai do terminal a cada 20 minutos, das 5h à meia-noite.",
                claim="A linha 210 tem uma saída por hora.",
                state="refutada",
            ),
            {"estado": "refutada", "rotulos": "verdadeiro_falso_nenhum"},
        ),
        Demonstration(
            "A feira orgânica acontece aos sábados na praça central.",
            _payload(
                context="A feira orgânica acontece aos sábados na praça central.",
                claim="A feira orgânica tem mais de 50 barracas.",
                state="insuficiente",
            ),
            {"estado": "insuficiente", "rotulos": "sim_nao_nenhuma"},
        ),
    ),
    "sentiment_exact": (
        Demonstration(
            "Avaliações de pacientes da Clínica Bem Viver.",
            _payload(
                text="Fui atendida rapidinho e a enfermeira foi super atenciosa. Recomendo a clínica!",
                polarity="positiva",
            ),
            {"modo": "binaria"},
        ),
        Demonstration(
            "Comentários de clientes de um restaurante com entrega.",
            _payload(
                text="O pedido chegou frio e com duas horas de atraso. Não peço mais.",
                polarity="negativa",
            ),
            {"modo": "ternaria"},
        ),
        Demonstration(
            "A biblioteca funciona de segunda a sexta, das 8h às 17h.",
            _payload(
                text="A biblioteca funciona de segunda a sexta, das 8h às 17h.",
                polarity="neutra",
            ),
            {"modo": "ternaria"},
        ),
    ),
    "intent_classification": (
        Demonstration(
            "O samba de roda é tocado em festas do Recôncavo Baiano.",
            _payload(utterance="Toca aquela playlist de samba de roda que eu ouvi ontem", scenario="tocar/jogar"),
        ),
        Demonstration(
            "Asa Branca foi composta por Luiz Gonzaga e Humberto Teixeira em 1947.",
            _payload(utterance="Quem compôs a música Asa Branca?", scenario="música"),
        ),
        Demonstration(
            "Lista de compras da semana: leite, café e pão.",
            _payload(utterance="Coloca leite e café na minha lista de compras", scenario="listas"),
        ),
    ),
    "numerical_reasoning": (
        Demonstration(
            "O ingresso do cinema custava R$ 20 em 2022 e passou a custar R$ 23 em 2024.",
            _payload(
                statement=(
                    "O ingresso do cinema custava R$ 20 em 2022 e passou a custar R$ 23 em 2024. "
                    "Qual foi a variação percentual do preço?"
                ),
                operation={
                    "operacao": "variacao_percentual",
                    "valor_a": 20,
                    "valor_b": 23,
                    "unidade": "",
                    "casas_decimais": 0,
                },
            ),
            {"operacao": "variacao_percentual"},
        ),
        Demonstration(
            "O estacionamento do posto de saúde tem 32 vagas, das quais 5 são reservadas a idosos.",
            _payload(
                statement=(
                    "O estacionamento do posto de saúde tem 32 vagas, das quais 5 são reservadas "
                    "a idosos. Que porcentagem das vagas é reservada a idosos?"
                ),
                operation={
                    "operacao": "proporcao",
                    "valor_a": 5,
                    "valor_b": 32,
                    "unidade": "",
                    "casas_decimais": 1,
                },
            ),
            {"operacao": "proporcao"},
        ),
        Demonstration(
            "A caixa-d'água da escola comporta 5.000 litros e estava com 3.250 litros pela manhã.",
            _payload(
                statement=(
                    "A caixa-d'água da escola comporta 5.000 litros e estava com 3.250 litros pela "
                    "manhã. Quantos litros faltavam para enchê-la?"
                ),
                operation={
                    "operacao": "diferenca",
                    "valor_a": 3250,
                    "valor_b": 5000,
                    "unidade": "litros",
                    "casas_decimais": 0,
                },
            ),
            {"operacao": "diferenca"},
        ),
    ),
    "procedural_qa": (
        Demonstration(
            "Para cadastrar um aparelho na rede da escola, acesse o portal com sua matrícula. Em "
            "seguida, informe o endereço físico do aparelho e aguarde a aprovação, que leva até "
            "24 horas. Se o pedido for recusado, procure a secretaria.",
            _payload(
                passage=(
                    "Para cadastrar um aparelho na rede da escola, acesse o portal com sua "
                    "matrícula. Em seguida, informe o endereço físico do aparelho e aguarde a "
                    "aprovação, que leva até 24 horas. Se o pedido for recusado, procure a "
                    "secretaria."
                ),
                question="Como cadastrar um aparelho na rede da escola e o que fazer se o pedido for recusado?",
                answer=(
                    "Acesse o portal com sua matrícula, informe o endereço físico do aparelho e "
                    "aguarde até 24 horas pela aprovação. Se o pedido for recusado, procure a "
                    "secretaria."
                ),
            ),
        ),
        Demonstration(
            "Para trocar um pneu furado, estacione em local plano, ligue o pisca-alerta e "
            "posicione o triângulo. Afrouxe os parafusos antes de erguer o carro com o macaco.",
            _payload(
                passage="",
                question="Quais são as etapas para trocar com segurança o pneu furado de um carro?",
                answer=(
                    "Estacione em local plano, ligue o pisca-alerta e posicione o triângulo. "
                    "Afrouxe os parafusos antes de erguer o carro com o macaco, troque o pneu, "
                    "aperte os parafusos e só então abaixe o carro."
                ),
            ),
        ),
    ),
}
assert tuple(DEMONSTRATIONS) == tuple(VARIANT_SPACES)

DIRECT_TASK_BLOCKS = {
    "reasoning": TaskBlock(
        stimulus=TASK_BLOCKS["reasoning"].stimulus,
        behavior=(
            "Combine dois fatos em uma inferência curta. Use resposta direta em texto normal; "
            "números derivados pertencem a numerical_reasoning."
        ),
        fields=(
            "question é a pergunta; conclusion é a conclusão; justification é a justificativa "
            "pública curta, exibida só quando a variante a pedir."
        ),
    ),
    "numerical_reasoning": TaskBlock(
        stimulus=TASK_BLOCKS["numerical_reasoning"].stimulus,
        behavior=(
            "Exiba os valores e unidades. Varie diferenças, proporções e variação percentual. "
            "O código deriva o gabarito a partir de operation."
        ),
        fields=TASK_BLOCKS["numerical_reasoning"].fields,
    ),
}


def variant_guidance(
    task: str, params: dict[str, Any], *, reasoning_style: str = "think",
) -> list[str]:
    """Lines that tell the generator how the assigned variant shapes the item."""

    if task == "closed_qa":
        if params.get("passagem") == "com":
            return [
                "Com passagem: copie em passage, como texto simples, o trecho que responde à pergunta."
            ]
        return [
            "Sem passagem: a pergunta precisa sobreviver à retirada do documento; nomeie nela o "
            "assunto e os qualificadores."
        ]
    if task == "summarization":
        limit = int(params.get("limite_palavras") or 0)
        if limit:
            return [
                f"Restrição de extensão: o código acrescenta 'Use no máximo {limit} palavras.' ao "
                f"pedido; output tem no máximo {limit} palavras. Não repita a restrição em instruction."
            ]
        return ["Sem restrição de extensão; output é mais curto que passage."]
    if task == "information_extraction":
        if params.get("formato") == "objeto_json":
            return [
                "Formato objeto_json: o código serializa fields como um objeto JSON e lista as "
                "chaves no pedido. Use chaves curtas em snake_case, sem acentos."
            ]
        return [
            "Formato pares: o código escreve 'campo = valor' separados por ponto e vírgula. Não "
            "use ponto e vírgula nem sinal de igual em chaves ou valores."
        ]
    if task == "rewrite":
        transformation = params.get("transformacao")
        if transformation == "encurtar":
            return ["Transformação: encurtar. output tem menos palavras que original."]
        if transformation == "duas_frases":
            return ["Transformação: reescrever em exatamente duas frases; diga isso em instruction."]
        return [
            "Transformação: mudar o registro, por exemplo de informal para formal ou para "
            "linguagem simples; diga qual em instruction."
        ]
    if task == "fact_checking":
        verdict = params["veredito"]
        return [
            f"Veredito pedido: {verdict}. Construa a afirmação para que ela seja {verdict} e use "
            f"verdict=\"{verdict}\". Varie entre afirmações confirmadas e refutadas."
        ]
    if task == "reasoning":
        if reasoning_style == "think":
            return [
                "O bloco de raciocínio é obrigatório, inclusive quando a chave histórica "
                "justificativa estiver marcada como nao. Desenvolva em justification todos os "
                "passos sustentados pelas premissas; conclusion contém somente a resposta final.",
                "O código acrescenta ao pedido uma solicitação de explicação detalhada, cria "
                "um único bloco de raciocínio e escreve a resposta final depois dele. Não "
                "reduza a explicação a uma afirmação que apenas repete a conclusão.",
            ]
        if params.get("justificativa") == "sim":
            return [
                "O código acrescenta 'Justifique brevemente.' ao pedido; a resposta exibida é "
                "conclusion seguida de justification."
            ]
        return ["A resposta exibida é só conclusion; justification fica no envelope."]
    if task == "multiple_choice_exact":
        return [f"Use exatamente {params['opcoes']} opções."]
    if task == "causal_multiple_choice":
        direction = params["pergunta"]
        return [f"Pergunte pela {direction}; use direction=\"{direction}\" e quatro opções."]
    if task == "binary_qa_exact":
        return [f"Classe pedida: a resposta correta é {params['resposta']}."]
    if task == "textual_entailment":
        mode = params["modo"]
        target = params["alvo"]
        labels = ", ".join(f"{state} → {label}" for state, label in ENTAILMENT_LABELS[mode].items())
        if target == "nao_implicacao":
            target_line = "Relação pedida: a premissa não implica a hipótese (contradicao ou neutra)."
        else:
            target_line = f"Relação pedida: {target}."
        return [f"Modo {mode}; o código exibe {labels}.", target_line]
    if task == "semantic_similarity":
        return [f"Nota pedida: {params['nota']}. Construa o par para que essa seja a nota correta."]
    if task == "fact_verification_exact":
        labels = FACT_VERIFICATION_LABELS[params["rotulos"]]
        shown = ", ".join(f"{state} → {label}" for state, label in labels.items())
        return [f"Estado pedido: {params['estado']}.", f"O código exibe {shown}."]
    if task == "sentiment_exact":
        if params["modo"] == "binaria":
            return [
                "Classificação binária: positiva ou negativa. Se a única leitura honesta for "
                "neutra, retorne applicable=false."
            ]
        return ["Classificação ternária: positiva, neutra ou negativa."]
    if task == "numerical_reasoning":
        if reasoning_style == "think":
            return [
                f"Operação pedida: {params['operacao']}.",
                "O código explica a identificação dos dados, a fórmula, a substituição dos "
                "valores, o denominador quando necessário, o arredondamento e a conferência "
                "do resultado antes de apresentar o gabarito final. Não gere um gabarito ou "
                "uma derivação paralela nos campos do envelope.",
            ]
        return [f"Operação pedida: {params['operacao']}."]
    return []


def answer_format(
    task: str, params: dict[str, Any], *, reasoning_style: str = "think",
) -> str:
    """Short description of the student's answer, as rendered by the code."""

    if task in {"multiple_choice_exact", "causal_multiple_choice", "brazilian_cultural_choice"}:
        if params.get("resposta") == "letra_ponto":
            return "letra da alternativa correta seguida de ponto, calculada pelo código"
        return "letra da alternativa correta, calculada pelo código"
    if task == "binary_qa_exact":
        return "Sim ou Não"
    if task == "textual_entailment":
        return " / ".join(dict.fromkeys(ENTAILMENT_LABELS[params["modo"]].values()))
    if task == "semantic_similarity":
        return "número de 1 a 5"
    if task == "fact_verification_exact":
        return " / ".join(FACT_VERIFICATION_LABELS[params["rotulos"]].values())
    if task == "sentiment_exact":
        return " / ".join(SENTIMENT_LABELS[params["modo"]])
    if task == "intent_classification":
        return "nome exato de um cenário do enum"
    if task == "classification":
        return "exatamente um dos rótulos de labels"
    if task == "extractive_qa":
        return "trecho literal e contíguo da passagem"
    if task == "information_extraction":
        if params.get("formato") == "objeto_json":
            return "objeto JSON serializado pelo código a partir de fields, sem cerca Markdown"
        return "linha 'campo = valor; campo = valor' montada pelo código a partir de fields"
    if task == "numerical_reasoning":
        if reasoning_style == "think":
            return (
                "um bloco <think>...</think> com a derivação matemática verificável, seguido "
                "do resultado final calculado pelo código a partir de operation"
            )
        return "resultado calculado pelo código a partir de operation"
    if task == "timeline":
        return "uma linha 'data — evento' por evento, montada pelo código"
    if task == "taxonomy":
        return "uma linha 'categoria: itens' por categoria, montada pelo código"
    if task == "fact_checking":
        return "veredito (Verdadeira ou Falsa) seguido da justificativa curta"
    if task == "reasoning":
        if reasoning_style == "think":
            return (
                "um bloco <think>...</think> obrigatório com explicação detalhada e verificável, "
                "seguido da conclusão final fora do bloco"
            )
        if params.get("justificativa") == "sim":
            return "conclusão seguida de justificativa pública curta, em texto normal"
        return "conclusão direta, em texto normal"
    if task == "closed_qa":
        return "resposta factual curta"
    return "texto em linguagem natural"


def choose_demonstration(
    task: str,
    params: dict[str, Any],
    *,
    seed: int,
    document_id: str,
) -> Demonstration:
    """Pick one demonstration deterministically among those with the same shape."""

    demos = DEMONSTRATIONS[task]
    keys = SHAPE_KEYS.get(task, ())
    compatible = [
        demo for demo in demos if all(demo.match.get(key) == params.get(key) for key in keys)
    ] or list(demos)
    return compatible[stable_int(seed, document_id, task, "demonstration") % len(compatible)]


def render_task_block(
    task: str, params: dict[str, Any], demonstration: Demonstration,
    *, reasoning_style: str = "think",
) -> str:
    block = DIRECT_TASK_BLOCKS.get(task, TASK_BLOCKS[task]) if reasoning_style == "direct" else TASK_BLOCKS[task]
    lines = [
        f"Tarefa {task} (catálogo {CATALOG_NUMBERS[task]}).",
        f"Estímulo visível: {block.stimulus}",
        f"Comportamento solicitado: {block.behavior}",
        f"Campos: {block.fields}",
    ]
    guidance = variant_guidance(task, params, reasoning_style=reasoning_style)
    if guidance:
        lines.append("Variante atribuída:")
        lines.extend(f"- {line}" for line in guidance)
    lines.extend(
        [
            "Demonstração sintética, de outro domínio; não copie seu conteúdo.",
            f"Fonte: {demonstration.source}",
            "JSON: " + json.dumps(demonstration.payload, ensure_ascii=False),
        ]
    )
    return "\n".join(lines)
