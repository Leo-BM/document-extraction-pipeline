"""Testes do OCR — foco no retry de falha transitória (bug real encontrado)."""
from __future__ import annotations

import io

import pytest
from PIL import Image

import pipeline.ocr as ocr_mod


def _blank_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (50, 20), "white").save(buf, format="PNG")
    return buf.getvalue()


class TestOcrRetry:
    def test_sucesso_primeira_tentativa(self, monkeypatch):
        monkeypatch.setattr(ocr_mod.pytesseract, "image_to_string", lambda *a, **k: "ok")
        assert ocr_mod.ocr_image(_blank_png()) == "ok"

    def test_retry_apos_falha_transitoria(self, monkeypatch):
        chamadas = {"n": 0}

        def flaky(*a, **k):
            chamadas["n"] += 1
            if chamadas["n"] < 2:
                raise RuntimeError("falha transitória do Tesseract")
            return "recuperado"

        monkeypatch.setattr(ocr_mod.pytesseract, "image_to_string", flaky)
        assert ocr_mod.ocr_image(_blank_png(), retries=2) == "recuperado"
        assert chamadas["n"] == 2

    def test_levanta_apos_esgotar_retries(self, monkeypatch):
        def sempre_falha(*a, **k):
            raise RuntimeError("falha permanente")

        monkeypatch.setattr(ocr_mod.pytesseract, "image_to_string", sempre_falha)
        with pytest.raises(RuntimeError, match="OCR falhou após"):
            ocr_mod.ocr_image(_blank_png(), retries=1)


class TestOcrPages:
    def test_concatena_paginas(self, monkeypatch):
        monkeypatch.setattr(ocr_mod, "ocr_image", lambda b: "pagina")
        result = ocr_mod.ocr_pages([_blank_png(), _blank_png()])
        assert result == "pagina\n\npagina"

    def test_pagina_com_falha_e_ignorada(self, monkeypatch):
        def meio_falha(b):
            raise RuntimeError("falha")

        monkeypatch.setattr(ocr_mod, "ocr_image", meio_falha)
        # Todas falham → string vazia, sem levantar
        assert ocr_mod.ocr_pages([_blank_png()]) == ""
