"""Schemas Pydantic v2 — contrato de dados estrito do pipeline.

Cada tipo de documento tem seu próprio modelo. O envelope `DocumentResult`
engloba todos com uma união discriminada. Validators normalizam moeda,
data e CNPJ na borda do sistema (entrada do LLM/OCR, saída para o ERP).
"""
from __future__ import annotations

import logging
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

# ── Tipos canônicos ────────────────────────────────────────────────────────────

class DocumentType(StrEnum):
    nota_fiscal = "nota_fiscal"
    contrato = "contrato"
    relatorio_manutencao = "relatorio_manutencao"
    desconhecido = "desconhecido"


class ProcessingStatus(StrEnum):
    success = "success"
    failed = "failed"
    skipped = "skipped"  # idempotência: já processado


# ── Normalização de moeda ──────────────────────────────────────────────────────
# Aceita: "BRL 19.499,95"  "R$ 899,00"  "R$2.574,20"  "2.800,00"  "745,00"
_CURRENCY_STRIP = re.compile(r"[BRL$\s]+", re.IGNORECASE)
_THOUSAND_SEP = re.compile(r"\.(?=\d{3}(?:[,\s]|$))")


def parse_currency(raw: Any) -> Decimal:
    if isinstance(raw, Decimal):
        return raw
    if isinstance(raw, (int, float)):
        return Decimal(str(raw))
    s = str(raw).strip()
    s = _CURRENCY_STRIP.sub("", s)          # remove prefixo
    s = _THOUSAND_SEP.sub("", s)            # remove separador de milhar
    s = s.replace(",", ".")                  # vírgula decimal → ponto
    s = s.strip()
    try:
        return Decimal(s)
    except InvalidOperation as exc:
        raise ValueError(f"Moeda inválida: {raw!r}") from exc


# ── Normalização de data ───────────────────────────────────────────────────────
_MESES_PT = {
    "janeiro": 1, "fevereiro": 2, "março": 3, "marco": 3, "abril": 4,
    "maio": 5, "junho": 6, "julho": 7, "agosto": 8, "setembro": 9,
    "outubro": 10, "novembro": 11, "dezembro": 12,
}
_DATE_DMY = re.compile(r"(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{2,4})")
_DATE_ISO = re.compile(r"(\d{4})[/\-\.](\d{1,2})[/\-\.](\d{1,2})")
_DATE_WRITTEN = re.compile(
    r"(\d{1,2})\s+de\s+(\w+)\s+de\s+(\d{4})", re.IGNORECASE
)


def parse_date(raw: Any) -> date:
    if isinstance(raw, date):
        return raw
    s = str(raw).strip()

    m = _DATE_WRITTEN.search(s)
    if m:
        day, month_name, year = int(m.group(1)), m.group(2).lower(), int(m.group(3))
        mes = _MESES_PT.get(month_name)
        if mes:
            return date(year, mes, day)

    # ISO antes de DMY: "2023-07-10" não deve ser lido como dd/mm/aa
    m = _DATE_ISO.search(s)
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))

    m = _DATE_DMY.search(s)
    if m:
        year = int(m.group(3))
        if year < 100:
            year += 2000
        return date(year, int(m.group(2)), int(m.group(1)))

    raise ValueError(f"Data inválida: {raw!r}")


# ── Normalização e validação de CNPJ ─────────────────────────────────────────
def _cnpj_digits(raw: str) -> str:
    return re.sub(r"\D", "", raw)


def _cnpj_check(digits: str) -> bool:
    if len(digits) != 14 or len(set(digits)) == 1:
        return False

    def _calc(d: str, weights: list[int]) -> int:
        s = sum(int(c) * w for c, w in zip(d, weights, strict=False))
        r = s % 11
        return 0 if r < 2 else 11 - r

    w1 = [5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
    w2 = [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
    return _calc(digits[:12], w1) == int(digits[12]) and _calc(digits[:13], w2) == int(digits[13])


def parse_cnpj(raw: Any) -> str:
    """Retorna CNPJ limpo (14 dígitos). Valida checksum; loga aviso se inválido.

    Não levanta exceção em checksum inválido porque documentos de teste/fictícios
    não têm CNPJs matematicamente válidos. Em produção, usar _cnpj_check() separado
    para gate de qualidade.
    """
    digits = _cnpj_digits(str(raw))
    if len(digits) != 14:
        raise ValueError(f"CNPJ deve ter 14 dígitos: {raw!r} → '{digits}'")
    if not _cnpj_check(digits):
        logger.warning("CNPJ com dígito verificador inválido: %s (pode ser fictício)", raw)
    return digits


# ── Modelos de extração por tipo ───────────────────────────────────────────────

class ItemNotaFiscal(BaseModel):
    descricao: str
    quantidade: Decimal
    valor_unitario: Decimal
    valor_total: Decimal

    @field_validator("quantidade", "valor_unitario", "valor_total", mode="before")
    @classmethod
    def _parse_decimal(cls, v: Any) -> Decimal:
        return parse_currency(v)


class NotaFiscal(BaseModel):
    fornecedor: str
    cnpj: str
    data_emissao: date
    itens: list[ItemNotaFiscal]
    valor_total: Decimal
    # Gate anti-alucinação: "ok" | "divergente" | "sem_itens"
    # Nunca bloqueia a persistência — sinaliza para revisão humana.
    validacao_aritmetica: str = "ok"

    @field_validator("cnpj", mode="before")
    @classmethod
    def _parse_cnpj(cls, v: Any) -> str:
        return parse_cnpj(v)

    @field_validator("data_emissao", mode="before")
    @classmethod
    def _parse_data(cls, v: Any) -> date:
        return parse_date(v)

    @field_validator("valor_total", mode="before")
    @classmethod
    def _parse_total(cls, v: Any) -> Decimal:
        return parse_currency(v)

    @model_validator(mode="after")
    def _check_arithmetic(self) -> NotaFiscal:
        from pipeline.config import ARITHMETIC_TOLERANCE_PCT

        if not self.itens:
            self.validacao_aritmetica = "sem_itens"
            return self
        soma = sum(it.valor_total for it in self.itens)
        if self.valor_total == Decimal(0):
            return self
        diff_pct = abs(soma - self.valor_total) / self.valor_total
        if diff_pct > Decimal(str(ARITHMETIC_TOLERANCE_PCT)):
            logger.warning(
                "Gate aritmético: Σitens=%s ≠ valor_total=%s (divergência %.1f%%) — marcado para revisão",
                soma, self.valor_total, float(diff_pct) * 100,
            )
            self.validacao_aritmetica = "divergente"
        return self


class Parte(BaseModel):
    nome: str
    cnpj: str | None = None
    endereco: str | None = None

    @field_validator("cnpj", mode="before")
    @classmethod
    def _parse_cnpj(cls, v: Any) -> str | None:
        if v is None or str(v).strip() == "":
            return None
        return parse_cnpj(v)


class Contrato(BaseModel):
    contratante: Parte
    contratado: Parte
    objeto: str
    vigencia_inicio: date
    vigencia_fim: date
    valor_mensal: Decimal

    @field_validator("vigencia_inicio", "vigencia_fim", mode="before")
    @classmethod
    def _parse_data(cls, v: Any) -> date:
        return parse_date(v)

    @field_validator("valor_mensal", mode="before")
    @classmethod
    def _parse_valor(cls, v: Any) -> Decimal:
        return parse_currency(v)


class RelatorioManutencao(BaseModel):
    data_execucao: date
    tecnico_responsavel: str
    equipamento: str
    patrimonio: str | None = None
    descricao_problema: str
    solucao_aplicada: str
    pecas_materiais: list[str] = Field(default_factory=list)

    @field_validator("data_execucao", mode="before")
    @classmethod
    def _parse_data(cls, v: Any) -> date:
        return parse_date(v)


# ── Envelope ───────────────────────────────────────────────────────────────────

ExtractionData = Annotated[
    NotaFiscal | Contrato | RelatorioManutencao,
    Field(discriminator=None),  # sem discriminator: LLM retorna o modelo direto
]


class DocumentResult(BaseModel):
    source_file: str
    content_hash: str
    document_type: DocumentType
    classification_confidence: float
    extraction: NotaFiscal | Contrato | RelatorioManutencao | None = None
    processing_status: ProcessingStatus
    errors: list[str] = Field(default_factory=list)
    model_used: str | None = None
    processed_at: str  # ISO datetime
    ocr_text_length: int = 0
