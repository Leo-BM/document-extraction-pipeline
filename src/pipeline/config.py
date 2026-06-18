from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── Raiz do projeto ────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_OUTPUT = ROOT / "data" / "output"
DATA_FAILED = ROOT / "data" / "failed"

for _d in (DATA_OUTPUT, DATA_FAILED):
    _d.mkdir(parents=True, exist_ok=True)

# ── Modelos LLM (pinados por ID para determinismo) ─────────────────────────────
HAIKU_MODEL: str = os.getenv("HAIKU_MODEL", "claude-haiku-4-5")
SONNET_MODEL: str = os.getenv("SONNET_MODEL", "claude-sonnet-4-6")
OPUS_MODEL: str = os.getenv("OPUS_MODEL", "claude-opus-4-8")

# ── Classificador ──────────────────────────────────────────────────────────────
CLASSIFY_CONFIDENCE_THRESHOLD: float = float(
    os.getenv("CLASSIFY_CONFIDENCE_THRESHOLD", "0.80")
)

# ── Extração ───────────────────────────────────────────────────────────────────
MAX_EXTRACT_RETRIES: int = int(os.getenv("MAX_EXTRACT_RETRIES", "2"))

# ── Tolerância aritmética (Σitens ≈ total) ────────────────────────────────────
ARITHMETIC_TOLERANCE_PCT: float = 0.01  # 1%
