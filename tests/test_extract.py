"""Testes de extração: assinatura de template, memoização e auto-correção.

Não chamam a API real — o LLM é sempre mockado.
"""
from __future__ import annotations

import json
from decimal import Decimal

import pytest

import pipeline.extract as ext_mod
from pipeline.schemas import DocumentType, NotaFiscal


@pytest.fixture(autouse=True)
def isolate_recipe_cache(monkeypatch, tmp_path):
    """Aponta o cache de receitas para tmp_path (isola dos artefatos reais)."""
    monkeypatch.setattr(ext_mod, "_RECIPE_CACHE_PATH", tmp_path / "recipe_cache.json")
    yield


_NOTA_OCR = """FATURA
Emitido em: 25/11/2024
Padaria Doce Sabor ME
Documento: 88.999.000/0001-11
Produtos
Total Geral R$745,00
"""

_NOTA_DICT = {
    "fornecedor": "Padaria Doce Sabor ME",
    "cnpj": "88.999.000/0001-11",
    "data_emissao": "2024-11-25",
    "itens": [{"descricao": "Pão", "quantidade": "1", "valor_unitario": "745,00", "valor_total": "745,00"}],
    "valor_total": "745,00",
}


class TestTemplateSignature:
    def test_deterministica(self):
        assert ext_mod._template_signature(_NOTA_OCR) == ext_mod._template_signature(_NOTA_OCR)

    def test_layouts_diferentes_assinaturas_diferentes(self):
        outro = "ORDEM DE SERVIÇO\nProfissional: João\nDefeito Encontrado\nReparo Efetuado\n"
        assert ext_mod._template_signature(_NOTA_OCR) != ext_mod._template_signature(outro)


class TestMemoizacao:
    def test_cache_hit_nao_chama_llm(self, monkeypatch):
        """Se a receita está cacheada e válida, extract() não chama o LLM."""
        # Popula o cache com uma receita válida para a assinatura deste texto
        sig = ext_mod._template_signature(_NOTA_OCR)
        cache = {sig: {DocumentType.nota_fiscal.value: _NOTA_DICT}}
        ext_mod._RECIPE_CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")

        # Qualquer chamada ao LLM deve falhar o teste
        def boom(*a, **k):
            raise AssertionError("LLM não deveria ser chamado em cache-hit")

        monkeypatch.setattr("pipeline.llm.parse_structured", boom)

        result = ext_mod.extract(_NOTA_OCR, DocumentType.nota_fiscal, filename="x.pdf")
        assert isinstance(result, NotaFiscal)
        assert result.valor_total == Decimal("745.00")

    def test_llm_path_salva_receita(self, monkeypatch):
        """Template novo → chama LLM → salva receita no cache."""
        chamadas = {"n": 0}

        def fake_parse(prompt, schema, **k):
            chamadas["n"] += 1
            return schema.model_validate(_NOTA_DICT)

        monkeypatch.setattr("pipeline.llm.parse_structured", fake_parse)

        result = ext_mod.extract(_NOTA_OCR, DocumentType.nota_fiscal, filename="x.pdf")
        assert isinstance(result, NotaFiscal)
        assert chamadas["n"] == 1

        # Receita foi persistida
        cache = json.loads(ext_mod._RECIPE_CACHE_PATH.read_text(encoding="utf-8"))
        sig = ext_mod._template_signature(_NOTA_OCR)
        assert sig in cache
        assert DocumentType.nota_fiscal.value in cache[sig]


class TestAutoCorrecao:
    def test_retry_apos_validation_error(self, monkeypatch):
        """Primeira tentativa inválida → re-prompt → sucesso."""
        chamadas = {"n": 0}

        def fake_parse(prompt, schema, **k):
            chamadas["n"] += 1
            if chamadas["n"] == 1:
                raise ValueError("JSON inválido na primeira tentativa")
            return schema.model_validate(_NOTA_DICT)

        monkeypatch.setattr("pipeline.llm.parse_structured", fake_parse)

        result = ext_mod.extract(_NOTA_OCR, DocumentType.nota_fiscal, filename="x.pdf")
        assert isinstance(result, NotaFiscal)
        assert chamadas["n"] == 2

    def test_esgota_retries_levanta(self, monkeypatch):
        def sempre_falha(prompt, schema, **k):
            raise ValueError("sempre inválido")

        monkeypatch.setattr("pipeline.llm.parse_structured", sempre_falha)

        with pytest.raises(ValueError, match="esgotou"):
            ext_mod.extract(_NOTA_OCR, DocumentType.nota_fiscal, filename="x.pdf")
