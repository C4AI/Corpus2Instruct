# Licenças e atribuição

A licença [MIT](LICENSE), já declarada pelo projeto antes da renomeação,
aplica-se ao código original do Corpus2Instruct. Dependências, modelos e
corpora conservam suas próprias licenças. O uso do framework não relicencia
textos de origem nem estabelece automaticamente a licença dos datasets gerados.

## Dependências

Consulte as versões instaladas e seus avisos originais. Entre as dependências
usadas pelo projeto estão componentes MIT (Pydantic, Typer, Rich), BSD
(python-dotenv, psutil) e Apache-2.0 (Tenacity, Datasets, Hugging Face Hub,
PyArrow, Transformers e vLLM). O `orjson` inclui termos próprios, entre eles
MPL-2.0; seus arquivos distribuídos são a referência para a versão utilizada.
Nenhuma dependência passa a ser MIT apenas por ser utilizada pelo framework.

## Modelos

Os model cards dos checkpoints abaixo declaram Apache-2.0 na consulta de
01/12/2026. Confira a revisão realmente utilizada, incluindo eventuais bases
e adaptações, antes de redistribuir pesos:

- [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
- [Muse-Glimmer-30B-FP8-block](https://huggingface.co/RedHatAI/Muse-Glimmer-30B-FP8-block),
  checkpoint histórico da rotulagem.
- [Gemma 4 31B QAT](https://huggingface.co/google/gemma-4-31B-it-qat-w4a16-ct).

O rotulador atual usa o checkpoint oficial
[Muse-Glimmer-30B da Meta](https://huggingface.co/meta-models/Muse-Glimmer-30B),
em BF16, fixado na revisão `1297fd7dfeac4598948a5d15886968435c81c2b7`.
Consulte o model card e os termos dessa revisão para o uso dos pesos.

O gerador da execução principal é escolhido separadamente. Não há licença
única presumida para todos os modelos que o framework pode executar.

## Corpora e dataset CutIA

O [pool CutIA](https://huggingface.co/datasets/br-llm-data/cutia-sft-base-pool-v1)
é um conjunto composto, marcado como `license: other`; ele não é coberto pela
MIT do framework. Seu card orienta preservar atribuição e consultar os termos
dos textos de origem:

- Conteúdo da Wikipedia e
  [wikipedia_rephrase_pt](https://huggingface.co/datasets/br-llm-data/wikipedia_rephrase_pt)
  envolve os termos CC BY-SA indicados pelas fontes.
- Para o [Carolina](https://huggingface.co/datasets/br-llm-data/Carolina_Wikipedia26TF_HIGH),
  confira a licença por documento no cabeçalho TEI, preservado em `meta`.

A licença e as atribuições da entrega `cutia-sft-v1` devem ser definidas a
partir dessas fontes e dos termos dos modelos empregados, separadamente da
licença do código.
