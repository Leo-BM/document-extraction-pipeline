"""Persistência: JSON consolidado + CSV por tipo + manifesto de execução."""
from __future__ import annotations

import json
import logging
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.config import DATA_FAILED, DATA_OUTPUT
from pipeline.schemas import (
    Contrato,
    DocumentResult,
    NotaFiscal,
    ProcessingStatus,
    RelatorioManutencao,
)

logger = logging.getLogger(__name__)


def _serializable(obj: Any) -> Any:
    import datetime as dt
    import decimal

    if isinstance(obj, decimal.Decimal):
        return float(obj)
    if isinstance(obj, (dt.date, dt.datetime)):
        return obj.isoformat()
    raise TypeError(f"Não serializável: {type(obj)}")


def save_results(
    results: list[DocumentResult],
    started_at: datetime,
    model_versions: dict[str, str],
) -> Path:
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    consolidated_path = DATA_OUTPUT / f"consolidated_{ts}.json"
    payload = [json.loads(r.model_dump_json()) for r in results]
    with consolidated_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=_serializable)
    logger.info("JSON consolidado: %s", consolidated_path)

    _save_csvs(results, ts)
    return _save_manifest(results, started_at, ts, model_versions)


def _save_csvs(results: list[DocumentResult], ts: str) -> None:
    nota_rows: list[dict[str, Any]] = []
    contrato_rows: list[dict[str, Any]] = []
    relatorio_rows: list[dict[str, Any]] = []

    for r in results:
        if r.processing_status != ProcessingStatus.success or r.extraction is None:
            continue
        base = {"arquivo": r.source_file, "hash": r.content_hash}
        ext = r.extraction

        if isinstance(ext, NotaFiscal):
            nota_rows.append({
                **base,
                "fornecedor": ext.fornecedor,
                "cnpj": ext.cnpj,
                "data_emissao": ext.data_emissao.isoformat(),
                "valor_total": float(ext.valor_total),
                "num_itens": len(ext.itens),
                "validacao_aritmetica": ext.validacao_aritmetica,
            })
        elif isinstance(ext, Contrato):
            contrato_rows.append({
                **base,
                "contratante": ext.contratante.nome,
                "contratado": ext.contratado.nome,
                "objeto": ext.objeto[:120],
                "vigencia_inicio": ext.vigencia_inicio.isoformat(),
                "vigencia_fim": ext.vigencia_fim.isoformat(),
                "valor_mensal": float(ext.valor_mensal),
            })
        elif isinstance(ext, RelatorioManutencao):
            relatorio_rows.append({
                **base,
                "data_execucao": ext.data_execucao.isoformat(),
                "tecnico": ext.tecnico_responsavel,
                "equipamento": ext.equipamento,
                "patrimonio": ext.patrimonio,
                "num_pecas": len(ext.pecas_materiais),
            })

    _write_csv(nota_rows, DATA_OUTPUT / f"nota_fiscal_{ts}.csv")
    _write_csv(contrato_rows, DATA_OUTPUT / f"contrato_{ts}.csv")
    _write_csv(relatorio_rows, DATA_OUTPUT / f"relatorio_manutencao_{ts}.csv")


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    logger.info("CSV: %s (%d linhas)", path.name, len(rows))


def _save_manifest(
    results: list[DocumentResult],
    started_at: datetime,
    ts: str,
    model_versions: dict[str, str],
) -> Path:
    ended_at = datetime.now(UTC)
    success = [r for r in results if r.processing_status == ProcessingStatus.success]
    failed = [r for r in results if r.processing_status == ProcessingStatus.failed]
    skipped = [r for r in results if r.processing_status == ProcessingStatus.skipped]

    type_counts: dict[str, int] = {}
    for r in success:
        key = r.document_type.value
        type_counts[key] = type_counts.get(key, 0) + 1

    manifest = {
        "pipeline_version": "0.1.0",
        "started_at": started_at.isoformat(),
        "ended_at": ended_at.isoformat(),
        "duration_seconds": round((ended_at - started_at).total_seconds(), 2),
        "model_versions": model_versions,
        "totals": {
            "total": len(results),
            "success": len(success),
            "failed": len(failed),
            "skipped": len(skipped),
        },
        "by_type": type_counts,
        "failed_files": [
            {"file": r.source_file, "errors": r.errors} for r in failed
        ],
    }

    manifest_path: Path = DATA_OUTPUT / f"manifest_{ts}.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    logger.info("Manifest: %s", manifest_path)
    return manifest_path


def send_to_dlq(result: DocumentResult, reason: str, exc: Exception | None = None) -> None:
    DATA_FAILED.mkdir(parents=True, exist_ok=True)
    dlq_path = DATA_FAILED / f"{Path(result.source_file).stem}.error.json"
    entry = {
        "source_file": result.source_file,
        "content_hash": result.content_hash,
        "reason": reason,
        "errors": result.errors,
        "traceback": traceback.format_exc() if exc else None,
        "timestamp": datetime.now(UTC).isoformat(),
    }
    with dlq_path.open("w", encoding="utf-8") as f:
        json.dump(entry, f, ensure_ascii=False, indent=2)
    logger.error("DLQ: %s → %s", result.source_file, dlq_path.name)
