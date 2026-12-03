# Evidências preservadas

A leitura principal está no [resumo do relatório](../relatorio-classificador-dataset.md).
As evidências abaixo preservam os números e as decisões sem incluir corpora,
bancos de execução nem credenciais no Git.

```mermaid
flowchart LR
    A[Relatório compacto] --> B[Fontes locais selecionadas]
    A --> C[Snapshot publicado no Hugging Face]
    B --> D[Índice SHA-256]
    E[Metadados históricos comprimidos] --> D
    F[Bancos e artefatos completos] --> G[Backup privado]
```

| Arquivo/pasta | Conteúdo |
| --- | --- |
| [bertimbau-audit.json](bertimbau-audit.json) | Auditoria do experimento posterior: números, fontes e independência das amostras |
| [local/](local/) | 27 fontes locais integrais: piloto, modelos, seleção, recibos e preparação da geração |
| [local-metadata-manifest.json](local-metadata-manifest.json) | Origem, tamanho, SHA-256 e localização de 433 arquivos locais |
| [historico-local.tar.gz](historico-local.tar.gz) | Demais metadados, configurações, resultados históricos e validação da migração; ~1,4 MB |
| [remote-cache.json](remote-cache.json) | Repositórios e revisões presentes no cache HF; snapshots podem estar incompletos |
| [environments/](environments/) | Versões instaladas e registro das exceções dos ambientes do cluster |
| [bootstrap-validation.json](bootstrap-validation.json) | Instalação limpa em CPU: três CLIs, dependências e 781 testes aprovados |
| [cluster-backup.json](cluster-backup.json) / [auditoria](cluster-backup-audit.json) | Backup privado completo, revisão e SHA-256; cobertura e integridade conferidas |
| [session-drafts.json](session-drafts.json) | Rascunhos históricos e resultados brutos de outras sessões, preservados no backup privado |
| [report-supplement.json](report-supplement.json) | Índice e hashes dos dados históricos das figuras e da projeção UMAP preservados no suplemento privado |
| `relatorio-hf-*` / `relatorio-resumo.json` | Snapshot remoto e métricas extraídas usados no relatório, com revisões e hashes |

O teste BERTimbau está preservado em [../bertimbau-teste/](../bertimbau-teste/):
script, métricas por tarefa, zero-shot e log. Ele não integra a rotulagem publicada.
[bertimbau-audit.json](bertimbau-audit.json) registra a sobreposição entre o
teste do GPT e o treino: 2 de 205 documentos por unidade, 1 por família.

Os recibos locais de publicação são históricos. O estado final de `train` e
`reserve` está documentado no snapshot remoto e no resumo do relatório.
Os arquivos de ambientes registram a execução anterior em Linux; a instalação
portável usa os extras descritos na [retomada](../retomada.md).
Os quatro arquivos de dependências que divergiam de `RECORD` foram copiados
para `.corpus2instruct/environment-patches/`, dentro do backup privado.

Para consultar os metadados históricos em uma pasta separada:

```bash
python3 -m tarfile -e docs/evidence/historico-local.tar.gz /tmp/corpus2instruct-evidence
```

O arquivo comprimido preserva os caminhos originais. As fontes individuais e
os membros do arquivo são conferíveis pelo índice SHA-256. A origem
`migration-backup/` corresponde ao backup da migração de 01/12/2026.
