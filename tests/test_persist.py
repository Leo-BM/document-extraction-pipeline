"""Testes de persistência: JSON consolidado, CSV por tipo, manifest e DLQ."""
from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

import pipeline.persist as persist_mod
from pipeline.schemas import (
    DocumentResult,
    DocumentType,
    NotaFiscal,
    ProcessingStatus,
)


@pytest.fixture(autouse=True)
def isolate_output(monkeypatch, tmp_path):
    out = tmp_path / "output"
    failed = tmp_path / "failed"
    out.mkdir()
    failed.mkdir()
    monkeypatch.setattr(persist_mod, "DATA_OUTPUT", out)
    monkeypatch.setattr(persist_mod, "DATA_FAILED", failed)
    return out, failed


def _nota_result() -> DocumentResult:
    nota = NotaFiscal.model_validate({
        "fornecedor": "Padaria Doce Sabor ME",
        "cnpj": "88.999.000/0001-11",
        "data_emissao": "2024-11-25",
        "itens": [{"descricao": "Pão", "quantidade": "1", "valor_unitario": "745,00", "valor_total": "745,00"}],
        "valor_total": "745,00",
    })
    return DocumentResult(
        source_file="005_6zwp.pdf",
        content_hash="abc123",
        document_type=DocumentType.nota_fiscal,
        classification_confidence=0.91,
        extraction=nota,
        processing_status=ProcessingStatus.success,
        processed_at=datetime.now(UTC).isoformat(),
    )


def _failed_result() -> DocumentResult:
    return DocumentResult(
        source_file="bad.pdf",
        content_hash="def456",
        document_type=DocumentType.desconhecido,
        classification_confidence=0.0,
        extraction=None,
        processing_status=ProcessingStatus.failed,
        errors=["Tipo desconhecido"],
        processed_at=datetime.now(UTC).isoformat(),
    )


class TestSaveResults:
    def test_gera_json_csv_manifest(self, isolate_output):
        out, _ = isolate_output
        results = [_nota_result(), _failed_result()]
        started = datetime.now(UTC)

        manifest_path = persist_mod.save_results(results, started, {"haiku": "claude-haiku-4-5"})

        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["totals"]["total"] == 2
        assert manifest["totals"]["success"] == 1
        assert manifest["totals"]["failed"] == 1
        assert manifest["by_type"]["nota_fiscal"] == 1

        # JSON consolidado e CSV de nota_fiscal existem
        assert list(out.glob("consolidated_*.json"))
        csvs = list(out.glob("nota_fiscal_*.csv"))
        assert csvs
        conteudo = csvs[0].read_text(encoding="utf-8-sig")
        assert "Padaria Doce Sabor ME" in conteudo
        assert "745.0" in conteudo  # Decimal serializado para o CSV

    def test_decimal_e_data_serializaveis_no_json(self, isolate_output):
        out, _ = isolate_output
        persist_mod.save_results([_nota_result()], datetime.now(UTC), {})
        consolidated = json.loads(next(out.glob("consolidated_*.json")).read_text(encoding="utf-8"))
        ext = consolidated[0]["extraction"]
        # Decimal → string preserva precisão de dinheiro no JSON estrito (correto p/ ERP)
        assert ext["valor_total"] == "745.00"
        assert ext["data_emissao"] == "2024-11-25"  # date → ISO


class TestDLQ:
    def test_send_to_dlq_escreve_arquivo(self, isolate_output):
        _, failed = isolate_output
        persist_mod.send_to_dlq(_failed_result(), reason="Tipo desconhecido")
        dlq_files = list(failed.glob("*.error.json"))
        assert len(dlq_files) == 1
        entry = json.loads(dlq_files[0].read_text(encoding="utf-8"))
        assert entry["source_file"] == "bad.pdf"
        assert entry["reason"] == "Tipo desconhecido"
