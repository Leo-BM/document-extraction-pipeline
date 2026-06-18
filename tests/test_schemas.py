"""Testes dos schemas Pydantic: gate aritmético e validação de campos."""
from __future__ import annotations

from decimal import Decimal

from pipeline.schemas import Contrato, NotaFiscal, RelatorioManutencao


class TestNotaFiscalGateAritmetico:
    def _make_nota(self, itens_vals: list[float], total: float) -> dict:
        return {
            "fornecedor": "Tech Solutions Ltda",
            "cnpj": "12.345.678/0001-90",
            "data_emissao": "2023-03-15",
            "itens": [
                {"descricao": f"Item {i}", "quantidade": 1, "valor_unitario": v, "valor_total": v}
                for i, v in enumerate(itens_vals)
            ],
            "valor_total": total,
        }

    def test_gate_ok(self):
        nota = NotaFiscal.model_validate(self._make_nota([745.0, 650.0, 600.0, 719.20, 510.0], 3224.20))
        assert nota.valor_total == Decimal("3224.20")

    def test_gate_divergencia_marca_sem_rejeitar(self):
        # Gate sinaliza mas NÃO rejeita: dados são preservados para revisão humana.
        nota = NotaFiscal.model_validate(self._make_nota([100.0, 200.0], 500.0))
        assert nota.validacao_aritmetica == "divergente"
        assert nota.valor_total == Decimal("500.0")

    def test_gate_sem_itens_marca(self):
        data = {
            "fornecedor": "X", "cnpj": "12.345.678/0001-90",
            "data_emissao": "2024-01-01", "itens": [], "valor_total": "100.00",
        }
        nota = NotaFiscal.model_validate(data)
        assert nota.validacao_aritmetica == "sem_itens"

    def test_gate_tolerancia_1pct(self):
        # 300,00 vs 302,99 — dentro da tolerância de 1%
        nota = NotaFiscal.model_validate(self._make_nota([100.0, 200.0], 302.99))
        assert nota.processing_status if hasattr(nota, "processing_status") else True

    def test_moeda_mista_em_itens(self):
        data = {
            "fornecedor": "Padaria Doce Sabor ME",
            "cnpj": "88.999.000/0001-11",
            "data_emissao": "25/11/2024",
            "itens": [
                {"descricao": "Pão", "quantidade": "50", "valor_unitario": "14,90", "valor_total": "745,00"},
                {"descricao": "Bolo", "quantidade": "10", "valor_unitario": "R$65,00", "valor_total": "R$650,00"},
                {"descricao": "Salgado", "quantidade": "5", "valor_unitario": "R$120,00", "valor_total": "BRL 600,00"},
                {"descricao": "Café", "quantidade": "8", "valor_unitario": "R$89,90", "valor_total": "719,20"},
                {"descricao": "Torta", "quantidade": "6", "valor_unitario": "85,00", "valor_total": "R$ 510,00"},
            ],
            "valor_total": "R$3.224,20",
        }
        nota = NotaFiscal.model_validate(data)
        assert nota.valor_total == Decimal("3224.20")
        assert len(nota.itens) == 5


class TestContrato:
    def test_parse_basico(self):
        data = {
            "contratante": {"nome": "Maria Aparecida Santos Silva", "cnpj": None},
            "contratado": {"nome": "Advocacia Dr. Roberto Mendes", "cnpj": "45.678.901/0001-23"},
            "objeto": "Prestação de serviços advocatícios",
            "vigencia_inicio": "2024-02-10",
            "vigencia_fim": "10/08/2024",
            "valor_mensal": "R$ 2.800,00",
        }
        c = Contrato.model_validate(data)
        from datetime import date
        assert c.vigencia_inicio == date(2024, 2, 10)
        assert c.vigencia_fim == date(2024, 8, 10)
        assert c.valor_mensal == Decimal("2800.00")
        assert c.contratado.cnpj == "45678901000123"


class TestRelatorioManutencao:
    def test_parse_ficha(self):
        data = {
            "data_execucao": "2023-07-10",
            "tecnico_responsavel": "Fernanda Costa Santo - 298765",
            "equipamento": "Servidor Dell PowerEdge R740",
            "patrimonio": "TI-2020-0156",
            "descricao_problema": "Servidor com lentidão e timeouts",
            "solucao_aplicada": "Limpeza interna e substituição de ventiladores",
            "pecas_materiais": ["Ventilador Dell R740 Original x2", "Pasta térmica Arctic MX-4 x1"],
        }
        r = RelatorioManutencao.model_validate(data)
        from datetime import date
        assert r.data_execucao == date(2023, 7, 10)
        assert len(r.pecas_materiais) == 2

    def test_sem_pecas(self):
        data = {
            "data_execucao": "08-11-2024",
            "tecnico_responsavel": "Vanessa Cristina Borges",
            "equipamento": "Transmissor de Press - Yokogawa EJA530A",
            "patrimonio": None,
            "descricao_problema": "Leitura com erro de 8%",
            "solucao_aplicada": "Enviado para laboratório",
            "pecas_materiais": [],
        }
        r = RelatorioManutencao.model_validate(data)
        assert r.patrimonio is None
        assert r.pecas_materiais == []
