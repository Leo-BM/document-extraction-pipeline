"""Constrói o dataset de treino do classificador a partir dos 50 PDFs reais.

Passos:
  1. OCR de todos os PDFs (com cache em data/ocr_cache.json para não re-OCR).
  2. Rotulagem provisória via bootstrap (âncoras de vocabulário).
  3. Treino TF-IDF+LogReg nos textos OCR reais + validação cruzada (acurácia).
  4. Persiste labels.json + ocr_cache.json + classifier.joblib.
  5. Relata distribuição de confiança e taxa de fallback estimada ao threshold.

Uso:
    python scripts/build_labels.py --input anexo_desafio_2
    python scripts/build_labels.py --input anexo_desafio_2 --review  # imprime baixa-confiança
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

# permite rodar como script (sem instalar o pacote)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pipeline.classify import (  # noqa: E402
    _build_anchor_training_data,
    _train,
)
from pipeline.config import CLASSIFY_CONFIDENCE_THRESHOLD, ROOT  # noqa: E402
from pipeline.ingestion import render_pdf  # noqa: E402
from pipeline.ocr import ocr_pages  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
logger = logging.getLogger("build_labels")

_OCR_CACHE = ROOT / "data" / "ocr_cache.json"
_LABELS = ROOT / "data" / "labels.json"
_CLASSIFIER = ROOT / "data" / "classifier.joblib"


def ocr_all(input_dir: Path) -> dict[str, str]:
    """OCR de todos os PDFs, com cache em disco."""
    cache: dict[str, str] = {}
    if _OCR_CACHE.exists():
        cache = json.loads(_OCR_CACHE.read_text(encoding="utf-8"))

    pdfs = sorted(input_dir.glob("*.pdf"))
    for i, pdf in enumerate(pdfs, 1):
        # Só pula se já há texto não-vazio em cache (resultados vazios são re-tentados)
        if cache.get(pdf.name, "").strip():
            continue
        print(f"  OCR [{i}/{len(pdfs)}] {pdf.name}…", flush=True)
        try:
            cache[pdf.name] = ocr_pages(render_pdf(pdf))
        except Exception as exc:
            logger.error("Falha no OCR de %s: %s", pdf.name, exc)
            cache[pdf.name] = ""

    _OCR_CACHE.parent.mkdir(parents=True, exist_ok=True)
    _OCR_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return cache


def bootstrap_label(ocr_texts: dict[str, str]) -> tuple[dict[str, str], dict[str, float]]:
    """Rotula provisoriamente cada doc via classificador de âncoras."""
    texts, labels = _build_anchor_training_data()
    boot = _train(texts, labels)

    provisional: dict[str, str] = {}
    confidences: dict[str, float] = {}
    for fname, text in ocr_texts.items():
        proba = boot.predict_proba([text])[0]
        idx = int(np.argmax(proba))
        provisional[fname] = boot.classes_[idx]
        confidences[fname] = float(proba[idx])
    return provisional, confidences


def cross_validate(ocr_texts: dict[str, str], labels: dict[str, str]) -> float:
    """Treina no texto real e mede acurácia por validação cruzada (leave-one-out-ish)."""
    from sklearn.model_selection import cross_val_score

    fnames = [f for f in ocr_texts if ocr_texts[f].strip()]
    X = [ocr_texts[f] for f in fnames]
    y = [labels[f] for f in fnames]

    # k=5 estratificado; com ~17 por classe é seguro
    pipe = _train(X, y)  # treina o final no dataset completo (para persistir)
    scores = cross_val_score(pipe, X, y, cv=5)
    return float(scores.mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "anexo_desafio_2")
    parser.add_argument("--review", action="store_true", help="lista docs de baixa confiança")
    args = parser.parse_args()

    print("== 1. OCR dos 50 PDFs ==")
    ocr_texts = ocr_all(args.input)
    validos = {k: v for k, v in ocr_texts.items() if v.strip()}
    print(f"   OCR concluído: {len(validos)}/{len(ocr_texts)} com texto.")

    print("\n== 2. Rotulagem bootstrap (âncoras) ==")
    labels, confs = bootstrap_label(validos)
    dist: dict[str, int] = {}
    for lbl in labels.values():
        dist[lbl] = dist.get(lbl, 0) + 1
    print(f"   Distribuição: {dist}")

    baixa = {f: c for f, c in confs.items() if c < CLASSIFY_CONFIDENCE_THRESHOLD}
    print(f"   Confiança bootstrap < {CLASSIFY_CONFIDENCE_THRESHOLD}: {len(baixa)}/{len(confs)} docs")
    if args.review and baixa:
        print("   Docs de baixa confiança (revisar rótulo):")
        for f, c in sorted(baixa.items(), key=lambda x: x[1]):
            print(f"     {f}: {labels[f]} (conf={c:.2f})")

    # Salva labels.json antes de treinar o classificador final (que os lê)
    _LABELS.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n== 3. Treino no texto OCR real + validação cruzada ==")
    cv_acc = cross_validate(validos, labels)
    print(f"   Acurácia (5-fold CV, treinado nos 50 reais): {cv_acc:.1%}")

    # mede confiança do classificador FINAL (treinado nos reais) sobre os próprios docs
    from pipeline.classify import _get_classifier, invalidate_classifier_cache
    invalidate_classifier_cache()
    clf = _get_classifier(validos)  # treina e salva usando labels.json
    final_confs = [float(np.max(clf.predict_proba([t])[0])) for t in validos.values()]
    abaixo = sum(1 for c in final_confs if c < CLASSIFY_CONFIDENCE_THRESHOLD)
    print(f"   Confiança média (classificador real): {np.mean(final_confs):.2f}")
    print(f"   Fallback ao LLM estimado: {abaixo}/{len(final_confs)} docs "
          f"({abaixo/len(final_confs):.0%})")

    print("\n== 4. Persistência ==")
    print(f"   labels.json salvo ({len(labels)} rótulos)")
    print(f"   classifier.joblib salvo: {_CLASSIFIER.exists()}")
    print(f"   ocr_cache.json salvo ({len(ocr_texts)} textos)")


if __name__ == "__main__":
    main()
