"""Seam de provedor LLM — trocar provedor = editar só este arquivo.

Todas as chamadas ao LLM do pipeline passam por aqui.
Usa messages.create() + JSON + Pydantic.model_validate() para saída estruturada
— abordagem estável e independente de versão do SDK.
"""
from __future__ import annotations

import json
import logging
import os
from typing import TypeVar

import anthropic
from pydantic import BaseModel

from pipeline.config import HAIKU_MODEL, SONNET_MODEL

logger = logging.getLogger(__name__)

_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY não definida. "
                "Copie .env.example para .env e preencha com sua chave de "
                "https://console.anthropic.com/settings/keys"
            )
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


M = TypeVar("M", bound=BaseModel)

_JSON_SUFFIX = (
    "\n\nResponda APENAS com JSON válido, sem markdown, sem explicações. "
    "Comece com { e termine com }."
)


def parse_structured(
    prompt: str,
    schema: type[M],
    model: str = HAIKU_MODEL,
    system: str = "",
    max_tokens: int = 2048,
) -> M:
    """Chama o LLM e retorna uma instância validada do schema Pydantic.

    Usa messages.create() com instrução de JSON puro, depois Pydantic.model_validate().
    Levanta ValidationError se o JSON não for válido contra o schema.
    """
    client = _get_client()

    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False, indent=2)
    full_system = (
        f"{system}\n\n"
        f"Retorne um objeto JSON que corresponda exatamente a este schema JSON:\n{schema_json}"
    ).strip()

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=full_system,
        messages=[{"role": "user", "content": prompt + _JSON_SUFFIX}],
    )

    from anthropic.types import TextBlock

    text_blocks = [b for b in response.content if isinstance(b, TextBlock)]
    raw_text = text_blocks[0].text if text_blocks else ""
    logger.debug(
        "LLM %s → %d in / %d out tokens",
        model,
        response.usage.input_tokens,
        response.usage.output_tokens,
    )

    # Extrai o JSON da resposta (pode haver texto antes/depois em modelos menos disciplinados)
    raw_text = raw_text.strip()
    start = raw_text.find("{")
    end = raw_text.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError(
            f"LLM não retornou JSON para {schema.__name__}: {raw_text[:200]!r}"
        )

    data = json.loads(raw_text[start:end])
    return schema.model_validate(data)


def classify_with_llm(text: str, model: str = SONNET_MODEL) -> tuple[str, float]:
    """Fallback de classificação via LLM para baixa confiança."""

    class ClassifyResult(BaseModel):
        document_type: str  # nota_fiscal | contrato | relatorio_manutencao | desconhecido
        confidence: float
        reasoning: str

    system = (
        "Você é um classificador de documentos empresariais brasileiros. "
        "Classifique o documento nos tipos: nota_fiscal, contrato, relatorio_manutencao, desconhecido. "
        "Baseie-se no vocabulário e conteúdo, NÃO no título."
    )
    prompt = f"Classifique este documento:\n\n{text[:3000]}"

    result = parse_structured(prompt, ClassifyResult, model=model, system=system)
    return result.document_type, result.confidence
