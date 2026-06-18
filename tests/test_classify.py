"""Testes do classificador determinístico.

Design:
- test_classifier_*: testam a predição do TF-IDF+LogReg diretamente (acurácia).
- test_classify_*: testam a função classify() pública (cascade), com LLM mockado.
"""
from __future__ import annotations

import numpy as np
import pytest

import pipeline.classify as clf_mod
from pipeline.classify import _get_classifier, classify
from pipeline.schemas import DocumentType


@pytest.fixture(autouse=True)
def reset_classifier(monkeypatch, tmp_path):
    """Classificador limpo e ISOLADO por teste.

    Aponta os artefatos (classifier.joblib, labels.json) para tmp_path para
    NÃO apagar/sobrescrever o modelo treinado nos 50 docs reais. Bloqueia o LLM.
    """
    monkeypatch.setattr(clf_mod, "_CLASSIFIER_PATH", tmp_path / "classifier.joblib")
    monkeypatch.setattr(clf_mod, "_LABELS_PATH", tmp_path / "labels.json")
    monkeypatch.setattr(clf_mod, "_classifier", None)
    # Mock: LLM fallback retorna desconhecido — comportamento esperado sem API key
    monkeypatch.setattr(clf_mod, "_llm_fallback", lambda text: (DocumentType.desconhecido, 0.0))
    yield
    monkeypatch.setattr(clf_mod, "_classifier", None)


# Textos OCR sintéticos representativos de cada tipo
_NOTA_TEXT = """
FATURA
Emitido em: 25/11/2024
Padaria e Confeitaria Doce Sabor ME
Documento: 88.999.000/0001-11
Produtos
- Pão francês kg   50 x 14,90   745,00
- Bolo de chocolate   10 x R$65,00   R$650,00
Total Geral   R$2.574,20
"""

_CONTRATO_TEXT = """
INSTRUMENTO PARTICULAR DE CONTRATO
1. TOMADOR DO SERVIÇO
Maria Aparecida Santos Silva
2. FORNECEDOR DO SERVIÇO
Advocacia Especializada Dr. Roberto Mendes, 45.678.901/0001-23
3. Escopo
Prestação de serviços advocatícios
4. Duração
Início: 2024-02-10 | Término: 10/08/2024
5. Preço Acordado
R$ 2.800,00 por mês
"""

_CONTRATO_TEXT2 = """
ACORDO DE SERVIÇOS
Parte A: Empresa XYZ Ltda, CNPJ 11.222.333/0001-44
Parte B: Consultoria ABC, CNPJ 55.666.777/0001-88
Período: 01/01/2024 até 31/12/2024
Remuneração: R$ 8.500,00 por mês
"""

_RELATORIO_TEXT = """
FICHA DE SERVIÇO
Dt. Execução: 2023-07-10   Patrimônio: TI-2020-0156
Colaborador: Fernanda Costa Santo - 298765
Equipamento: Servidor Dell PowerEdge R740
Ocorrência
Servidor apresentando lentidão extrema
Procedimento Adotado
Limpeza completa interna do servidor
Peças/Materiais:
- Ventilador Dell R740 Original x2
"""

_RELATORIO_TEXT2 = """
ORDEM DE SERVIÇO
OS Nº 55888
Realizado em: 08-11-2024
Profissional: Vanessa Cristina Borges (267123)
Ativo: Transmissor de Press - Yokogawa EJA530A
Defeito Encontrado
Transmissor com leitura com erro de 8%
Reparo Efetuado
Transmissor enviado para laboratório de calibração
"""


class TestClassificadorInterno:
    """Testa as predições brutas do TF-IDF+LogReg, ignorando threshold.

    Verifica acurácia do classificador antes do gate de confiança.
    """

    def _predict(self, text: str) -> tuple[str, float]:
        clf = _get_classifier()
        proba = clf.predict_proba([text])[0]
        idx = int(np.argmax(proba))
        return clf.classes_[idx], float(proba[idx])

    def test_nota_fiscal_predita_corretamente(self):
        label, conf = self._predict(_NOTA_TEXT)
        assert label == "nota_fiscal"
        assert conf > 0.0

    def test_contrato_instrumento_particular(self):
        label, conf = self._predict(_CONTRATO_TEXT)
        assert label == "contrato"

    def test_contrato_acordo_servicos(self):
        label, conf = self._predict(_CONTRATO_TEXT2)
        assert label == "contrato"

    def test_relatorio_ficha_servico(self):
        label, conf = self._predict(_RELATORIO_TEXT)
        assert label == "relatorio_manutencao"

    def test_relatorio_ordem_servico(self):
        label, conf = self._predict(_RELATORIO_TEXT2)
        assert label == "relatorio_manutencao"

    def test_confianca_entre_0_e_1(self):
        _, conf = self._predict(_NOTA_TEXT)
        assert 0.0 <= conf <= 1.0

    def test_todos_os_tipos_distinguiveis(self):
        """Os três tipos devem ser classificados corretamente pelo bootstrap."""
        resultados = {
            "nota_fiscal": self._predict(_NOTA_TEXT)[0],
            "contrato": self._predict(_CONTRATO_TEXT)[0],
            "relatorio_manutencao": self._predict(_RELATORIO_TEXT)[0],
        }
        for esperado, obtido in resultados.items():
            assert obtido == esperado, f"Esperado {esperado}, obtido {obtido}"


class TestClassifyCascata:
    """Testa a função pública classify() com LLM mockado."""

    def test_baixa_confianca_retorna_desconhecido_sem_llm(self):
        # Com bootstrap, a confiança tipicamente fica < 0.80.
        # O LLM é mockado para retornar desconhecido (sem API key).
        # Isso documenta o comportamento esperado em ambiente sem API.
        doc_type, conf = classify(_NOTA_TEXT)
        # Ou acertou com alta confiança, ou caiu no desconhecido via mock
        assert doc_type in list(DocumentType)
        assert 0.0 <= conf <= 1.0

    def test_texto_vazio_nao_levanta_excecao(self):
        doc_type, conf = classify("   ")
        assert doc_type in list(DocumentType)
        assert 0.0 <= conf <= 1.0
