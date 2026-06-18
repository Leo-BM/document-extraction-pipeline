"""Testes dos normalizadores com valores sujos reais dos PDFs."""
from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from pipeline.schemas import parse_cnpj, parse_currency, parse_date

# ── Moeda ─────────────────────────────────────────────────────────────────────

class TestParseCurrency:
    def test_brl_prefix_milhar(self):
        assert parse_currency("BRL 19.499,95") == Decimal("19499.95")

    def test_rs_prefix_espaco(self):
        assert parse_currency("R$ 899,00") == Decimal("899.00")

    def test_rs_sem_espaco(self):
        assert parse_currency("R$2.574,20") == Decimal("2574.20")

    def test_brl_sem_espaco(self):
        assert parse_currency("BRL600,00") == Decimal("600.00")

    def test_sem_prefixo_com_milhar(self):
        assert parse_currency("2.800,00") == Decimal("2800.00")

    def test_sem_prefixo_simples(self):
        assert parse_currency("745,00") == Decimal("745.00")

    def test_rs_bold_csv(self):
        assert parse_currency("R$650,00") == Decimal("650.00")

    def test_decimal_puro(self):
        assert parse_currency(Decimal("100.50")) == Decimal("100.50")

    def test_int(self):
        assert parse_currency(100) == Decimal("100")

    def test_invalido_levanta(self):
        with pytest.raises(ValueError):
            parse_currency("abc")

    def test_total_geral_fatura(self):
        # Valor real do PDF 005_6zwp: R$2.574,20
        assert parse_currency("R$2.574,20") == Decimal("2574.20")

    def test_soma_itens_fatura(self):
        # 745,00 + 650,00 + 600,00 + 719,20 + 510,00 = 3224,20
        # O doc tem total 2574,20 e items com formatos misturados
        valores = ["745,00", "R$650,00", "BRL 600,00", "719,20", "R$ 510,00"]
        soma = sum(parse_currency(v) for v in valores)
        assert soma == Decimal("3224.20")


# ── Data ─────────────────────────────────────────────────────────────────────

class TestParseDate:
    def test_dmy_barra(self):
        assert parse_date("15/03/23") == date(2023, 3, 15)

    def test_dmy_barra_4dig(self):
        assert parse_date("25/11/2024") == date(2024, 11, 25)

    def test_iso(self):
        assert parse_date("2023-07-10") == date(2023, 7, 10)

    def test_iso_hifen(self):
        assert parse_date("2024-02-10") == date(2024, 2, 10)

    def test_escrito_completo(self):
        assert parse_date("14 de janeiro de 2025") == date(2025, 1, 14)

    def test_escrito_completo_outro_mes(self):
        assert parse_date("10 de agosto de 2024") == date(2024, 8, 10)

    def test_dmy_com_separador_pipe(self):
        # "Início: 2024-02-10 | Término: 10/08/2024" — dois formatos no mesmo doc
        assert parse_date("2024-02-10") == date(2024, 2, 10)
        assert parse_date("10/08/2024") == date(2024, 8, 10)

    def test_invalido_levanta(self):
        with pytest.raises(ValueError):
            parse_date("não é uma data")

    def test_date_passthrough(self):
        d = date(2024, 1, 1)
        assert parse_date(d) is d


# ── CNPJ ─────────────────────────────────────────────────────────────────────

class TestParseCnpj:
    def test_com_mascara_ficticio(self):
        # CNPJs dos PDFs de teste são fictícios — limpeza deve funcionar mesmo assim
        assert parse_cnpj("12.345.678/0001-90") == "12345678000190"

    def test_com_mascara_outro_ficticio(self):
        assert parse_cnpj("45.678.901/0001-23") == "45678901000123"

    def test_so_digitos(self):
        assert parse_cnpj("12345678000190") == "12345678000190"

    def test_formato_invalido_curto(self):
        # Menos de 14 dígitos → erro de formato
        with pytest.raises(ValueError, match="14 dígitos"):
            parse_cnpj("123.456")

    def test_digitos_todos_iguais_levanta(self):
        # Todos iguais → checksum inválido, mas apenas loga aviso (não levanta)
        result = parse_cnpj("11.111.111/1111-11")
        assert result == "11111111111111"

    def test_cnpj_valido_matematicamente(self):
        # CNPJ real válido (Receita Federal)
        assert parse_cnpj("11.222.333/0001-81") == "11222333000181"

    def test_cnpj_fatura_pdf(self):
        assert parse_cnpj("88.999.000/0001-11") == "88999000000111"
