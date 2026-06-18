"""Extração estruturada via LLM (Haiku) sobre texto OCR.

Fluxo:
  1. Assinatura de template (hash dos rótulos/cabeçalhos detectados no texto).
  2. Template já visto → aplica "receita" cacheada (extração determinística).
  3. Template novo → LLM extrai → armazena receita no cache.
  4. Valida contra schema Pydantic (inclui gate aritmético para nota_fiscal).
  5. Falha de validação → re-prompt com mensagem de erro (auto-correção, ≤ N tentativas).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any, TypeAlias

from pipeline.config import HAIKU_MODEL, MAX_EXTRACT_RETRIES, ROOT
from pipeline.schemas import (
    Contrato,
    DocumentType,
    NotaFiscal,
    RelatorioManutencao,
)

logger = logging.getLogger(__name__)

_RECIPE_CACHE_PATH = ROOT / "data" / "recipe_cache.json"

ExtractedData: TypeAlias = NotaFiscal | Contrato | RelatorioManutencao


# ── Cache de receitas ──────────────────────────────────────────────────────────

def _load_recipe_cache() -> dict[str, Any]:
    if _RECIPE_CACHE_PATH.exists():
        with _RECIPE_CACHE_PATH.open(encoding="utf-8") as f:
            data: dict[str, Any] = json.load(f)
            return data
    return {}


def _save_recipe_cache(cache: dict[str, Any]) -> None:
    _RECIPE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _RECIPE_CACHE_PATH.open("w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def _template_signature(text: str) -> str:
    """Hash dos rótulos de campo detectados — representa o 'template' do doc."""
    # Detecta padrões tipo "CAMPO:" ou "Campo" em início de linha
    labels = sorted(set(re.findall(r"(?m)^([A-ZÀ-Ú][A-Za-zÀ-ú\s]{2,30})(?:\s*:|\s*\|)", text)))
    sig = "|".join(labels[:20])
    return hashlib.sha1(sig.encode()).hexdigest()[:12]


# ── Prompts por tipo ───────────────────────────────────────────────────────────

_SYSTEM_BASE = (
    "Você é um extrator de dados de documentos empresariais brasileiros. "
    "Extraia APENAS os dados presentes no texto OCR fornecido — nunca invente valores. "
    "Retorne JSON estrito conforme o schema. "
    "Moeda: sempre string no formato '1234,56' (decimal com vírgula, sem prefixo). "
    "Data: formato ISO yyyy-mm-dd. "
    "CNPJ: string com pontos e barras (ex: 12.345.678/0001-90)."
)

_PROMPTS: dict[str, str] = {
    DocumentType.nota_fiscal: (
        "Extraia do texto OCR abaixo os dados da NOTA FISCAL / FATURA:\n\n"
        "- fornecedor: nome da empresa emitente\n"
        "- cnpj: CNPJ do emitente (com máscara)\n"
        "- data_emissao: data de emissão\n"
        "- itens: lista de itens [{descricao, quantidade, valor_unitario, valor_total}]\n"
        "- valor_total: total geral do documento\n\n"
        "ATENÇÃO: O documento pode usar 'BRL' ou 'R$' para moeda — normalize para decimal.\n\n"
        "Texto OCR:\n{text}"
    ),
    DocumentType.contrato: (
        "Extraia do texto OCR abaixo os dados do CONTRATO:\n\n"
        "- contratante: {nome, cnpj (opcional), endereco (opcional)} — quem contrata (tomador/parte A/contratante)\n"
        "- contratado: {nome, cnpj (opcional), endereco (opcional)} — quem presta o serviço (fornecedor/parte B)\n"
        "- objeto: descrição do serviço contratado\n"
        "- vigencia_inicio: data de início\n"
        "- vigencia_fim: data de término\n"
        "- valor_mensal: valor mensal (campo pode se chamar 'Remuneração', 'Preço Acordado' ou similar)\n\n"
        "ATENÇÃO: Os rótulos dos campos VARIAM entre templates — use o significado, não o nome exato.\n\n"
        "Texto OCR:\n{text}"
    ),
    DocumentType.relatorio_manutencao: (
        "Extraia do texto OCR abaixo os dados do RELATÓRIO DE MANUTENÇÃO:\n\n"
        "- data_execucao: data de execução do serviço\n"
        "- tecnico_responsavel: nome do técnico (campo pode ser 'Colaborador', 'Profissional' etc.)\n"
        "- equipamento: descrição do equipamento\n"
        "- patrimonio: código de patrimônio/ativo (se presente; null se ausente)\n"
        "- descricao_problema: descrição do defeito/ocorrência\n"
        "- solucao_aplicada: procedimento/reparo efetuado\n"
        "- pecas_materiais: lista de peças/materiais usados (lista vazia se nenhum)\n\n"
        "ATENÇÃO: Os rótulos variam ('Ocorrência'↔'Defeito', 'Procedimento'↔'Reparo') — use o conteúdo.\n\n"
        "Texto OCR:\n{text}"
    ),
}

_SCHEMA_MAP: dict[DocumentType, type[ExtractedData]] = {
    DocumentType.nota_fiscal: NotaFiscal,
    DocumentType.contrato: Contrato,
    DocumentType.relatorio_manutencao: RelatorioManutencao,
}


# ── Extração principal ─────────────────────────────────────────────────────────

def extract(
    text: str,
    doc_type: DocumentType,
    filename: str = "",
) -> ExtractedData:
    """Extrai campos estruturados de `text` para o tipo `doc_type`.

    Raises:
        ValueError: se todos os retries esgotarem sem produzir dados válidos.
    """
    if doc_type not in _SCHEMA_MAP:
        raise ValueError(f"Tipo sem schema de extração: {doc_type}")

    schema = _SCHEMA_MAP[doc_type]
    prompt_template = _PROMPTS[doc_type]

    # Tenta primeiro via receita cacheada (extração determinística de template repetido)
    sig = _template_signature(text)
    recipe_cache = _load_recipe_cache()
    if sig in recipe_cache and doc_type.value in recipe_cache[sig]:
        logger.debug("Template %s conhecido — tentando receita cacheada", sig)
        try:
            return schema.model_validate(recipe_cache[sig][doc_type.value])
        except Exception as e:
            logger.warning("Receita cacheada inválida para %s: %s — reextraindo via LLM", sig, e)

    # LLM extraction com auto-correção
    return _extract_with_llm(text, doc_type, schema, prompt_template, sig, recipe_cache, filename)


def _extract_with_llm(
    text: str,
    doc_type: DocumentType,
    schema: type[ExtractedData],
    prompt_template: str,
    sig: str,
    recipe_cache: dict[str, Any],
    filename: str,
) -> ExtractedData:
    from pipeline.llm import parse_structured

    # replace (não .format): os prompts contêm chaves literais {campo} do JSON-alvo
    prompt = prompt_template.replace("{text}", text[:4000])  # limite p/ Haiku (200k ctx)
    last_error: str = ""

    for attempt in range(1, MAX_EXTRACT_RETRIES + 2):
        try:
            if attempt > 1:
                # Auto-correção: re-prompt com o erro anterior
                correction_note = (
                    f"\n\nTENTATIVA ANTERIOR FALHOU com erro: {last_error}\n"
                    "Corrija e retorne JSON válido."
                )
                current_prompt = prompt + correction_note
            else:
                current_prompt = prompt

            result = parse_structured(
                current_prompt,
                schema,
                model=HAIKU_MODEL,
                system=_SYSTEM_BASE,
            )

            # Sucesso — armazena receita no cache
            if sig not in recipe_cache:
                recipe_cache[sig] = {}
            recipe_cache[sig][doc_type.value] = json.loads(result.model_dump_json())
            _save_recipe_cache(recipe_cache)

            logger.info("Extração OK para '%s' (tentativa %d)", filename, attempt)
            return result

        except Exception as e:
            last_error = str(e)
            logger.warning(
                "Tentativa %d/%d falhou para '%s': %s",
                attempt,
                MAX_EXTRACT_RETRIES + 1,
                filename,
                last_error[:200],
            )

    raise ValueError(
        f"Extração esgotou {MAX_EXTRACT_RETRIES + 1} tentativas para '{filename}': {last_error}"
    )
