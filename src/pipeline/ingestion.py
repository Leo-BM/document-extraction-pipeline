"""Varredura de PDFs, content-hash e render de páginas para imagem."""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF

from pipeline.config import DATA_RAW

logger = logging.getLogger(__name__)

# DPI usado no render — 150 é rápido e suficiente para OCR em docs limpos
RENDER_DPI = 150


@dataclass
class DocumentMeta:
    path: Path
    content_hash: str
    page_images: list[bytes] = field(default_factory=list)  # PNG em memória


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def render_pdf(path: Path, dpi: int = RENDER_DPI) -> list[bytes]:
    """Renderiza cada página do PDF como PNG (bytes) via PyMuPDF."""
    images: list[bytes] = []
    try:
        doc = fitz.open(str(path))
        matrix = fitz.Matrix(dpi / 72, dpi / 72)
        for page in doc:
            pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB)
            images.append(pix.tobytes("png"))
        doc.close()
    except Exception:
        logger.exception("Falha ao renderizar %s", path.name)
        raise
    return images


def load_documents(raw_dir: Path = DATA_RAW) -> list[DocumentMeta]:
    """Varre raw_dir, calcula hash e renderiza cada PDF."""
    pdfs = sorted(raw_dir.glob("*.pdf"))
    if not pdfs:
        logger.warning("Nenhum PDF encontrado em %s", raw_dir)
        return []

    docs: list[DocumentMeta] = []
    for pdf_path in pdfs:
        try:
            content_hash = _sha256(pdf_path)
            page_images = render_pdf(pdf_path)
            docs.append(DocumentMeta(path=pdf_path, content_hash=content_hash, page_images=page_images))
            logger.debug("Carregado %s (hash=%s…, páginas=%d)", pdf_path.name, content_hash[:8], len(page_images))
        except Exception:
            logger.exception("Ignorando %s (erro na ingestão)", pdf_path.name)

    logger.info("Ingestão: %d/%d PDFs carregados", len(docs), len(pdfs))
    return docs
