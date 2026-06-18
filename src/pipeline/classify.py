"""Classificação em cascata: determinístico (TF-IDF+LogReg) → fallback LLM.

Etapa 1 (barata, ~US$0): TF-IDF + Logistic Regression sobre texto OCR.
Etapa 2 (rara): fallback LLM quando confiança < CLASSIFY_CONFIDENCE_THRESHOLD
                 ou quando o classificador não foi treinado ainda.

O classificador aprende com labels fornecidos (arquivo labels.json na raiz)
ou via bootstrap por âncoras de vocabulário. Após o treinamento, é serializado
em data/classifier.joblib para reutilização (determinismo entre execuções).
"""
from __future__ import annotations

import json
import logging

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from pipeline.config import CLASSIFY_CONFIDENCE_THRESHOLD, ROOT
from pipeline.schemas import DocumentType

logger = logging.getLogger(__name__)

_CLASSIFIER_PATH = ROOT / "data" / "classifier.joblib"
_LABELS_PATH = ROOT / "data" / "labels.json"

# ── Âncoras de vocabulário para bootstrap ─────────────────────────────────────
# Classificar por SIGNIFICADO: nota_fiscal fala de produtos/total/emissão;
# contrato fala de vigência/partes/remuneração; relatório fala de defeito/reparo.
_ANCHOR_TEXTS: dict[DocumentType, list[str]] = {
    DocumentType.nota_fiscal: [
        "fatura nota fiscal emitido em produto quantidade valor unitário valor total "
        "total geral cnpj documento fornecedor item descricao emissao",
        "produtos faturamento nota emitida cliente fornecedor total geral",
        "itens fatura emitido pagamento valor bruto desconto valor liquido",
    ],
    DocumentType.contrato: [
        "contrato acordo serviços prestação tomador fornecedor parte contratante "
        "contratado vigência duração início término remuneração preço acordado objeto escopo "
        "instrumento particular cláusula honorários rescisão",
        "contrato vigência partes objeto valor mensal prestação serviços",
        "acordo serviços tomador fornecedor remuneração período duração",
    ],
    DocumentType.relatorio_manutencao: [
        "ordem serviço ficha serviço manutenção reparo defeito encontrado ocorrência "
        "procedimento adotado profissional colaborador ativo patrimônio equipamento "
        "realizado em modelo local peças materiais situação",
        "manutenção reparo defeito ativo equipamento profissional data execução",
        "ficha serviço ordem serviço ocorrência solução peças colaborador",
    ],
}

_CANONICAL = {
    "nota_fiscal": DocumentType.nota_fiscal,
    "contrato": DocumentType.contrato,
    "relatorio_manutencao": DocumentType.relatorio_manutencao,
    "desconhecido": DocumentType.desconhecido,
}

_classifier: Pipeline | None = None


def _build_anchor_training_data() -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    for doc_type, samples in _ANCHOR_TEXTS.items():
        for sample in samples:
            texts.append(sample)
            labels.append(doc_type.value)
    return texts, labels


def _load_labels_file() -> dict[str, str] | None:
    """Carrega labels.json: {filename: tipo_canonico}."""
    if _LABELS_PATH.exists():
        with _LABELS_PATH.open(encoding="utf-8") as f:
            data: dict[str, str] = json.load(f)
            return data
    return None


def _train(texts: list[str], labels: list[str]) -> Pipeline:
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=10_000,
            sublinear_tf=True,
            min_df=1,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=5.0,
            solver="lbfgs",
        )),
    ])
    pipeline.fit(texts, labels)
    return pipeline


def _get_classifier(ocr_texts: dict[str, str] | None = None) -> Pipeline:
    """Retorna o classificador, treinando-o se necessário."""
    global _classifier

    if _classifier is not None:
        return _classifier

    if _CLASSIFIER_PATH.exists():
        _classifier = joblib.load(_CLASSIFIER_PATH)
        logger.info("Classificador carregado de %s", _CLASSIFIER_PATH)
        return _classifier

    logger.info("Treinando classificador…")

    labels_map = _load_labels_file()
    if labels_map and ocr_texts:
        texts, labels = [], []
        for fname, label in labels_map.items():
            if fname in ocr_texts:
                texts.append(ocr_texts[fname])
                labels.append(label)
        if texts:
            _classifier = _train(texts, labels)
            _CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(_classifier, _CLASSIFIER_PATH)
            logger.info("Classificador treinado com %d amostras rotuladas e salvo", len(texts))
            return _classifier

    # Bootstrap por âncoras (sem labels manuais)
    texts, labels = _build_anchor_training_data()
    _classifier = _train(texts, labels)
    _CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(_classifier, _CLASSIFIER_PATH)
    logger.info("Classificador treinado via bootstrap (âncoras) — %d amostras", len(texts))
    return _classifier


def classify(
    text: str,
    filename: str = "",
    ocr_corpus: dict[str, str] | None = None,
) -> tuple[DocumentType, float]:
    """Classifica um texto OCR.

    Retorna (DocumentType, confiança).
    Cai em LLM se confiança < CLASSIFY_CONFIDENCE_THRESHOLD.
    """
    clf = _get_classifier(ocr_corpus)

    try:
        proba = clf.predict_proba([text])[0]
        classes = clf.classes_
        idx = int(np.argmax(proba))
        best_label: str = classes[idx]
        confidence: float = float(proba[idx])
    except Exception:
        logger.exception("Erro no classificador determinístico — usando LLM")
        return _llm_fallback(text)

    doc_type = _CANONICAL.get(best_label, DocumentType.desconhecido)

    if confidence >= CLASSIFY_CONFIDENCE_THRESHOLD:
        logger.debug(
            "Classificado como %s (conf=%.2f) — determinístico", doc_type, confidence
        )
        return doc_type, confidence

    logger.info(
        "Confiança baixa %.2f para %s em '%s' — fallback LLM", confidence, best_label, filename
    )
    return _llm_fallback(text)


def _llm_fallback(text: str) -> tuple[DocumentType, float]:
    from pipeline.llm import classify_with_llm

    try:
        raw_type, conf = classify_with_llm(text)
        doc_type = _CANONICAL.get(raw_type, DocumentType.desconhecido)
        logger.info("LLM classificou como %s (conf=%.2f)", doc_type, conf)
        return doc_type, conf
    except Exception:
        logger.exception("Fallback LLM de classificação falhou")
        return DocumentType.desconhecido, 0.0


def invalidate_classifier_cache() -> None:
    """Remove o cache do classificador em disco (útil após novos rótulos)."""
    global _classifier
    _classifier = None
    if _CLASSIFIER_PATH.exists():
        _CLASSIFIER_PATH.unlink()
