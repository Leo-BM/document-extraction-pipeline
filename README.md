# Pipeline de Extração Estruturada de Documentos

**Desafio Técnico 2 · Engenheiro(a) de IA (Pleno)**

Pipeline de **ingestão → classificação → extração → validação → persistência** de 50 PDFs
escaneados (Nota Fiscal, Contrato de Prestação de Serviços, Relatório de Manutenção) em JSON
estruturado para alimentar um ERP.

Prioridades, nesta ordem: **confiabilidade · manutenibilidade · eficiência de custos.**

---

## Resultado

| Métrica | Valor |
|---------|-------|
| Documentos processados | **50 / 50** |
| Falhas estruturais | **0** |
| Acurácia do classificador (5-fold CV) | **96%** |
| Docs classificados sem tocar o LLM | **82%** (41/50) |
| Notas com divergência aritmética sinalizadas | **14** (gate anti-alucinação ativo) |
| Custo de classificação | **~R$ 0** (determinístico, local) |
| Custo estimado de extração (50 docs, Haiku) | **< US$ 1** |

---

## Justificativa da Arquitetura

### Princípio central: cascata "barato → caro"

Cada etapa usa a ferramenta mais barata que resolve o problema com confiabilidade. O LLM só
entra quando é insubstituível.

```
PDF escaneado
  │
  ├─ (1) OCR (Tesseract) ──────────────────────── grátis, determinístico, sem alucinação
  │
  ├─ (2) Classificação: TF-IDF + Regressão Logística ── ~R$ 0, 96% de acurácia
  │         └── confiança < 80% ──► fallback LLM (18% dos docs)
  │
  ├─ (3) Extração: LLM barato (Haiku) sobre texto OCR ── ~US$ 0,001/doc
  │         └── template já visto ──► receita em cache (LLM não dispara)
  │
  ├─ (4) Validação: Pydantic + gate aritmético ── detecta alucinação, nunca descarta dado
  │
  └─ (5) Persistência: JSON + CSV por tipo + manifest de auditoria
              └── falhas estruturais ──► data/failed/ (dead-letter queue)
```

### Por que OCR e não visão multimodal?

Os PDFs são renders digitais limpos. Tesseract extrai o texto de graça, de forma determinística
e sem risco de alucinação de caracteres. Um LLM de visão custaria por imagem, consumiria muito
mais tokens e poderia inventar valores — o cenário oposto do que queremos para um ERP.

### Por que TF-IDF + Regressão Logística e não LLM para classificar?

As 3 classes têm vocabulário claramente distinto: "remuneração/vigência/partes" nunca aparece
em relatórios; "defeito/reparo/equipamento" nunca aparece em notas. TF-IDF aprende esses pesos
por palavra — é exatamente o regime em que o método clássico vence o LLM em custo e velocidade,
mantendo acurácia equivalente. Gastar um LLM numa decisão fechada entre 3 opções seria
desperdício puro.

Resultado medido: **96% de acurácia em validação cruzada 5-fold** (avaliação honesta — cada
documento foi testado por um modelo que nunca o viu no treino).

### Por que LLM na extração?

Cada tipo de documento tem **múltiplos templates** com rótulos que variam entre si:

| Tipo | Templates encontrados | Campos que mudam |
|------|-----------------------|------------------|
| Contrato | ACORDO DE SERVIÇOS · INSTRUMENTO PARTICULAR | `Parte A/B` ↔ `TOMADOR/FORNECEDOR`; `Remuneração` ↔ `Preço Acordado` |
| Relatório | FICHA DE SERVIÇO · ORDEM DE SERVIÇO | `Colaborador` ↔ `Profissional`; `Ocorrência` ↔ `Defeito Encontrado` |

Parser por regex ou template é frágil e quebra a cada formato novo. O LLM entende o significado
do campo independentemente do rótulo — é a ferramenta certa para este problema.

### Por que o LLM não alucina?

Três camadas:

1. **Texto OCR como verdade-base:** o LLM recebe o texto extraído e é instruído a nunca inventar
   valores que não estejam no documento.
2. **Saída estruturada via Pydantic:** se o LLM retornar um campo com tipo errado ou formato
   inválido, o schema rejeita e dispara auto-correção (re-prompt com a mensagem de erro).
3. **Gate aritmético:** `Σ(itens) ≈ valor_total` com tolerância de 1%. Divergência não descarta
   o documento — **sinaliza** o campo `validacao_aritmetica: "divergente"` para revisão humana
   no ERP. Dado preservado, anomalia visível.

### Eficiência de custo em escala

- **Memoização de template:** o pipeline aprende a "receita" de extração de cada layout (hash
  dos rótulos). Quando o mesmo template aparece de novo, não há chamada ao LLM. Conforme os
  formatos se repetem em escala, o custo de extração tende a zero.
- **Modelo barato:** Haiku sobre texto (não imagem) — ordens de magnitude mais barato que GPT-4
  ou modelos de visão.
- **Batches API:** −50% de custo para processamento assíncrono em volume.
- **Idempotência por SHA-256:** reexecução pula documentos já processados. Nenhum token gasto
  duas vezes no mesmo arquivo.

---

## Estrutura do Projeto

```
franq-pipeline/
├── src/pipeline/
│   ├── config.py        # constantes centrais (modelos, thresholds, caminhos)
│   ├── ingestion.py     # PDF → SHA-256 + renderização PyMuPDF
│   ├── ocr.py           # Tesseract com retry em falha transitória
│   ├── classify.py      # TF-IDF + LogReg + fallback LLM
│   ├── extract.py       # extração LLM + memoização de template + auto-correção
│   ├── llm.py           # seam do provedor — trocar fornecedor = editar 1 arquivo
│   ├── schemas.py       # Pydantic: contrato de dados, normalização, gate aritmético
│   ├── persist.py       # JSON + CSV + manifest + dead-letter queue
│   └── run.py           # orquestrador principal
├── scripts/
│   ├── build_labels.py          # OCR + bootstrap labeling + treino + validação cruzada
│   └── run_offline_extraction.py # extração E2E sem API (dados OCR pré-extraídos)
├── tests/
│   ├── test_normalizers.py  # moeda, data, CNPJ — com os valores sujos reais dos PDFs
│   ├── test_schemas.py      # gate aritmético, modelos Pydantic
│   ├── test_classify.py     # classificador + templates alternativos
│   ├── test_ocr.py          # retry em falha transitória
│   ├── test_extract.py      # memoização de template + auto-correção
│   └── test_persist.py      # JSON/CSV/manifest/DLQ
├── data/
│   ├── raw/             # 50 PDFs de entrada (versionados)
│   ├── output/          # artefatos gerados (gitignore)
│   └── failed/          # dead-letter queue (gitignore)
├── .env.example         # template de variáveis de ambiente
└── pyproject.toml
```

---

## Como rodar

### Pré-requisitos

```bash
# macOS
brew install tesseract tesseract-lang
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env  # edite: ANTHROPIC_API_KEY=sk-ant-...
```

> A chave de API vem do [console.anthropic.com](https://console.anthropic.com/settings/keys)
> (API pré-paga, diferente da assinatura Claude.ai).

### Passo 1 — Treinar o classificador (sem API, ~30s)

```bash
.venv/bin/python scripts/build_labels.py --input anexo_desafio_2 --review
```

Saída esperada:
```
OCR concluído: 50/50 com texto.
Distribuição: {relatorio_manutencao: 19, nota_fiscal: 14, contrato: 17}
Acurácia (5-fold CV): 96.0%
Confiança média: 0.84 · Fallback LLM estimado: 9/50 (18%)
```

Gera `data/ocr_cache.json`, `data/labels.json`, `data/classifier.joblib`.

### Passo 2 — Rodar o pipeline completo (usa API para extração)

```bash
.venv/bin/python -m pipeline.run --input anexo_desafio_2 --output data/output
```

Saídas em `data/output/`:
- `consolidated_<ts>.json` — todos os resultados
- `nota_fiscal_<ts>.csv`, `contrato_<ts>.csv`, `relatorio_manutencao_<ts>.csv`
- `manifest_<ts>.json` — auditoria (modelos, métricas, duração)

Documentos com falha estrutural → `data/failed/<nome>.error.json`

**Flag útil:**
```bash
# forçar reprocessamento ignorando cache de idempotência
.venv/bin/python -m pipeline.run --input anexo_desafio_2 --skip-cache
```

### Rodar sem chave de API

OCR, classificação, treino e todos os 59 testes funcionam sem API. Só a etapa de extração
de campos precisa da chave. Sem ela, documentos que dependeriam do LLM são marcados como
falha de forma segura — nenhum dado inventado.

---

## Qualidade de dados

Os normalizers aceitam os formatos sujos reais encontrados nos PDFs:

| Campo | Formatos aceitos | Saída |
|-------|-----------------|-------|
| Moeda | `BRL 19.499,95` · `R$ 899,00` · `745,00` | `Decimal` (nunca `float`) |
| Data | `14 de janeiro de 2025` · `10/08/2024` · `2024-02-10` | `date` ISO |
| CNPJ | `12.345.678/0001-90` · `12345678000190` | string 14 dígitos |

`Decimal` (não `float`) para dinheiro: `0.1 + 0.2` em float dá `0.30000000000000004` —
inaceitável num sistema financeiro.

---

## Testes

```bash
.venv/bin/python -m pytest -q
# 59 passed in ~3s
```

```bash
# lint + tipos
.venv/bin/ruff check src/ tests/ scripts/
.venv/bin/mypy src/ --ignore-missing-imports
```

**Status: 59 testes ✓ · ruff ✓ · mypy ✓**

Os testes encontraram dois bugs reais durante o desenvolvimento:

**Bug 1 — `.format()` com chaves literais nos prompts quebraria toda extração**
Os prompts descrevem o JSON-alvo com `{descricao, quantidade, ...}`. O `.format(text=...)` do
Python tentava preencher `descricao` como parâmetro → `KeyError`. Impacto: 0 documentos seriam
extraídos. Correção: `.replace("{text}", ...)`.

**Bug 2 — OCR cacheava resultado vazio em falha transitória**
O Tesseract falhou uma vez sob pressão de memória ao processar os 50 PDFs em sequência. O script
persistiu `""` no cache — o documento ficaria perdido para sempre. Correção: retry no OCR +
não cachear resultado vazio.

---

## Decisões de engenharia

**Seam de provedor (`llm.py`):** todo acesso ao LLM passa por um único arquivo. Trocar a Anthropic
por outro provedor = editar `llm.py`. O restante do pipeline não sabe qual API está por baixo.

**`DocumentType` como StrEnum:** a classificação é por vocabulário aprendido, não por palavra-chave
do nome do tipo. "ACORDO DE SERVIÇOS" e "INSTRUMENTO PARTICULAR DE CONTRATO" são ambos `contrato`;
"FICHA DE SERVIÇO" e "ORDEM DE SERVIÇO" são ambos `relatorio_manutencao`.

**Classe `desconhecido`:** se o classificador não atingir confiança mínima e nem o LLM tiver
certeza, o documento é marcado como `desconhecido` — nunca se inventa um tipo.

**`try/except` por documento:** um PDF ruim nunca derruba o lote. Os outros 49 continuam.

**Manifest de auditoria:** cada execução gera um `manifest.json` com modelos usados, contagens
por tipo, sucessos/falhas e duração. Trilha completa para reprodutibilidade.

---

## Variáveis de ambiente

```bash
# .env.example
ANTHROPIC_API_KEY=sk-ant-...sua-chave...

# Opcionais (valores padrão abaixo)
HAIKU_MODEL=claude-haiku-4-5
SONNET_MODEL=claude-sonnet-4-6
OPUS_MODEL=claude-opus-4-8
CLASSIFY_CONFIDENCE_THRESHOLD=0.80
MAX_EXTRACT_RETRIES=2
```

A chave **nunca** aparece em logs nem é versionada (`.env` está no `.gitignore`).
