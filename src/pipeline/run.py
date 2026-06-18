"""Orquestrador principal do pipeline.

Uso:
    python -m pipeline.run --input data/raw --output data/output
    python -m pipeline.run --input data/raw --output data/output --skip-cache
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from pipeline.config import (
    DATA_OUTPUT,
    DATA_RAW,
    HAIKU_MODEL,
    OPUS_MODEL,
    SONNET_MODEL,
)
from pipeline.schemas import DocumentResult, DocumentType, ProcessingStatus

if TYPE_CHECKING:
    from pipeline.ingestion import DocumentMeta

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline.run")

# Arquivo de idempotência: hash → resultado anterior
_PROCESSED_CACHE_FILE = DATA_OUTPUT / ".processed_hashes.json"


def _load_processed(skip_cache: bool) -> dict[str, str]:
    """Retorna {content_hash: source_file} já processados com sucesso."""
    if skip_cache or not _PROCESSED_CACHE_FILE.exists():
        return {}
    with _PROCESSED_CACHE_FILE.open(encoding="utf-8") as f:
        data: dict[str, str] = json.load(f)
        return data


def _save_processed(cache: dict[str, str]) -> None:
    DATA_OUTPUT.mkdir(parents=True, exist_ok=True)
    with _PROCESSED_CACHE_FILE.open("w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def _process_document(
    doc: DocumentMeta,
    ocr_corpus: dict[str, str],
) -> DocumentResult:
    """Processa um único documento: OCR → classificação → extração → validação."""
    from pipeline import classify as clf_module
    from pipeline import extract as ext_module
    from pipeline.ocr import ocr_pages
    from pipeline.schemas import DocumentType

    now = datetime.now(UTC).isoformat()
    fname = doc.path.name

    # ── OCR ────────────────────────────────────────────────────────────────────
    ocr_text = ocr_pages(doc.page_images)
    ocr_corpus[fname] = ocr_text

    # ── Classificação ──────────────────────────────────────────────────────────
    doc_type, confidence = clf_module.classify(ocr_text, filename=fname, ocr_corpus=ocr_corpus)

    if doc_type == DocumentType.desconhecido:
        return DocumentResult(
            source_file=fname,
            content_hash=doc.content_hash,
            document_type=doc_type,
            classification_confidence=confidence,
            extraction=None,
            processing_status=ProcessingStatus.failed,
            errors=["Classificação não atingiu confiança mínima — tipo desconhecido"],
            model_used=None,
            processed_at=now,
            ocr_text_length=len(ocr_text),
        )

    # ── Extração ───────────────────────────────────────────────────────────────
    try:
        extraction = ext_module.extract(ocr_text, doc_type, filename=fname)
        return DocumentResult(
            source_file=fname,
            content_hash=doc.content_hash,
            document_type=doc_type,
            classification_confidence=confidence,
            extraction=extraction,
            processing_status=ProcessingStatus.success,
            errors=[],
            model_used=HAIKU_MODEL,
            processed_at=now,
            ocr_text_length=len(ocr_text),
        )
    except Exception as exc:
        return DocumentResult(
            source_file=fname,
            content_hash=doc.content_hash,
            document_type=doc_type,
            classification_confidence=confidence,
            extraction=None,
            processing_status=ProcessingStatus.failed,
            errors=[str(exc)],
            model_used=HAIKU_MODEL,
            processed_at=now,
            ocr_text_length=len(ocr_text),
        )


def run(raw_dir: Path, output_dir: Path, skip_cache: bool = False) -> list[DocumentResult]:
    started_at = datetime.now(UTC)
    logger.info("Pipeline iniciado — input=%s output=%s", raw_dir, output_dir)

    from pipeline.ingestion import load_documents
    from pipeline.persist import save_results, send_to_dlq

    # ── Ingestão ───────────────────────────────────────────────────────────────
    docs = load_documents(raw_dir)
    if not docs:
        logger.warning("Nenhum documento encontrado. Encerrando.")
        return []

    processed_cache = _load_processed(skip_cache)
    results: list[DocumentResult] = []
    ocr_corpus: dict[str, str] = {}

    # ── Processamento por documento ────────────────────────────────────────────
    for i, doc in enumerate(docs, 1):
        fname = doc.path.name
        logger.info("[%d/%d] %s", i, len(docs), fname)

        # Idempotência: pular se já processado com sucesso
        if doc.content_hash in processed_cache and not skip_cache:
            logger.info("  → skipped (já processado, hash=%s…)", doc.content_hash[:8])
            results.append(DocumentResult(
                source_file=fname,
                content_hash=doc.content_hash,
                document_type=DocumentType.desconhecido,
                classification_confidence=0.0,
                extraction=None,
                processing_status=ProcessingStatus.skipped,
                errors=[],
                model_used=None,
                processed_at=datetime.now(UTC).isoformat(),
                ocr_text_length=0,
            ))
            continue

        try:
            result = _process_document(doc, ocr_corpus)
        except Exception as exc:
            logger.exception("Erro inesperado em %s", fname)
            result = DocumentResult(
                source_file=fname,
                content_hash=doc.content_hash,
                document_type=DocumentType.desconhecido,
                classification_confidence=0.0,
                extraction=None,
                processing_status=ProcessingStatus.failed,
                errors=[f"Erro inesperado: {exc}"],
                model_used=None,
                processed_at=datetime.now(UTC).isoformat(),
                ocr_text_length=0,
            )

        results.append(result)

        if result.processing_status == ProcessingStatus.success:
            processed_cache[doc.content_hash] = fname
            _save_processed(processed_cache)
            logger.info("  → %s (conf=%.2f) ✓", result.document_type.value, result.classification_confidence)
        else:
            send_to_dlq(result, reason="; ".join(result.errors))
            logger.warning("  → FALHA: %s", "; ".join(result.errors[:2]))

    # ── Persistência ───────────────────────────────────────────────────────────
    model_versions = {
        "haiku": HAIKU_MODEL,
        "sonnet": SONNET_MODEL,
        "opus": OPUS_MODEL,
    }
    manifest_path = save_results(results, started_at, model_versions)

    # ── Resumo ─────────────────────────────────────────────────────────────────
    success = sum(1 for r in results if r.processing_status == ProcessingStatus.success)
    failed = sum(1 for r in results if r.processing_status == ProcessingStatus.failed)
    skipped = sum(1 for r in results if r.processing_status == ProcessingStatus.skipped)
    logger.info(
        "Concluído: %d sucesso | %d falha | %d skipped — manifest: %s",
        success, failed, skipped, manifest_path.name,
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline de extração de documentos (Franq)")
    parser.add_argument("--input", type=Path, default=DATA_RAW, help="Diretório com os PDFs")
    parser.add_argument("--output", type=Path, default=DATA_OUTPUT, help="Diretório de saída")
    parser.add_argument("--skip-cache", action="store_true", help="Reprocessa tudo ignorando o cache de hashes")
    args = parser.parse_args()

    results = run(args.input, args.output, skip_cache=args.skip_cache)
    failed = [r for r in results if r.processing_status == ProcessingStatus.failed]
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
