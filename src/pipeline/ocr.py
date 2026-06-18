"""OCR sobre imagens PNG via Tesseract — grátis, determinístico, sem alucinação."""
from __future__ import annotations

import io
import logging

import pytesseract
from PIL import Image

logger = logging.getLogger(__name__)

# PT-BR como idioma primário; '+eng' garante fallback p/ termos em inglês
_LANG = "por+eng"
# PSM 6: assume bloco de texto uniforme — bom para docs de página inteira
_CONFIG = "--psm 6"


def ocr_image(png_bytes: bytes, retries: int = 2) -> str:
    """Extrai texto de uma imagem PNG (bytes) via Tesseract.

    Faz retry em falha transitória (Tesseract pode falhar sob pressão de
    memória/IO ao processar muitas imagens grandes em sequência).
    """
    img = Image.open(io.BytesIO(png_bytes))
    last_exc: Exception | None = None
    for attempt in range(1, retries + 2):
        try:
            text: str = pytesseract.image_to_string(img, lang=_LANG, config=_CONFIG)
            return text
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            logger.warning("OCR falhou (tentativa %d/%d): %s", attempt, retries + 1, exc)
    raise RuntimeError(f"OCR falhou após {retries + 1} tentativas") from last_exc


def ocr_pages(page_images: list[bytes]) -> str:
    """Concatena o texto OCR de todas as páginas de um documento."""
    parts: list[str] = []
    for i, img_bytes in enumerate(page_images):
        try:
            parts.append(ocr_image(img_bytes))
        except Exception:
            logger.warning("Página %d ignorada no OCR", i + 1)
    return "\n\n".join(parts).strip()
