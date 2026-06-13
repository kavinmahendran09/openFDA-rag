"""
Runtime configuration for the agent API.

- PROVIDER: chat / planner / workers (Gemini or OpenAI)
- EMBEDDING_PROVIDER: query vectors for Qdrant — MUST match how the collection was built
- Secrets only in `.env` (API keys, Postgres password)
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent

# =============================================================================
# LLM (chat) — comment one, use the other
# =============================================================================
#PROVIDER = "gemini"
PROVIDER = "openai"

# =============================================================================
# Embeddings (Qdrant search) — MUST match ingestion vectors
# Current collection `drug_label_chunks` was built with OpenAI text-embedding-3-small.
# Keep EMBEDDING_PROVIDER = "openai" until you re-embed the full corpus with Gemini.
# =============================================================================
EMBEDDING_PROVIDER = "openai"
# EMBEDDING_PROVIDER = "gemini"  # only after re-running embed_sync + qdrant_ingest with Gemini

MODELS: dict[str, dict[str, str]] = {
    "gemini": {
        "llm": "gemini-2.5-flash",
        "embedding": "gemini-embedding-001",
    },
    "openai": {
        "llm": "gpt-4o-mini",
        "embedding": "text-embedding-3-small",
    },
}

# Must match Qdrant collection size (OpenAI ingest = 1536)
EMBEDDING_DIMENSIONS = 1536

# Ingested with OpenAI — used to warn if EMBEDDING_PROVIDER is wrong
QDRANT_INDEX_EMBEDDING_PROVIDER = "openai"


class Provider(str, Enum):
    GEMINI = "gemini"
    OPENAI = "openai"


@dataclass(frozen=True)
class LLMConfig:
    llm_provider: Provider
    embedding_provider: Provider
    llm_model: str
    embedding_model: str
    embedding_dimensions: int

    @property
    def provider(self) -> Provider:
        """Backward compat: alias for llm_provider."""
        return self.llm_provider


def load_env() -> None:
    load_dotenv(ROOT / ".env")


def _parse_provider(name: str, value: str) -> Provider:
    raw = value.strip().lower()
    try:
        return Provider(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be 'gemini' or 'openai', got: {raw!r}") from exc


@lru_cache
def get_llm_config() -> LLMConfig:
    load_env()
    llm_provider = _parse_provider("PROVIDER", PROVIDER)
    embedding_provider = _parse_provider("EMBEDDING_PROVIDER", EMBEDDING_PROVIDER)
    llm_models = MODELS[llm_provider.value]
    embed_models = MODELS[embedding_provider.value]
    config = LLMConfig(
        llm_provider=llm_provider,
        embedding_provider=embedding_provider,
        llm_model=llm_models["llm"],
        embedding_model=embed_models["embedding"],
        embedding_dimensions=EMBEDDING_DIMENSIONS,
    )
    _validate_keys(config)
    _warn_embedding_mismatch(config)
    return config


def _validate_keys(config: LLMConfig) -> None:
    if config.llm_provider == Provider.GEMINI and not os.getenv("GEMINI_API_KEY", "").strip():
        raise RuntimeError("PROVIDER is gemini — add GEMINI_API_KEY to .env")
    if config.llm_provider == Provider.OPENAI and not os.getenv("OPENAI_API_KEY", "").strip():
        raise RuntimeError("PROVIDER is openai — add OPENAI_API_KEY to .env")
    if config.embedding_provider == Provider.GEMINI and not os.getenv("GEMINI_API_KEY", "").strip():
        raise RuntimeError("EMBEDDING_PROVIDER is gemini — add GEMINI_API_KEY to .env")
    if config.embedding_provider == Provider.OPENAI and not os.getenv("OPENAI_API_KEY", "").strip():
        raise RuntimeError("EMBEDDING_PROVIDER is openai — add OPENAI_API_KEY to .env")


def _warn_embedding_mismatch(config: LLMConfig) -> None:
    if config.embedding_provider.value != QDRANT_INDEX_EMBEDDING_PROVIDER:
        warnings.warn(
            f"EMBEDDING_PROVIDER={config.embedding_provider.value} but Qdrant index "
            f"was built with {QDRANT_INDEX_EMBEDDING_PROVIDER}. "
            "Similarity scores will be near zero and results will be wrong. "
            f"Set EMBEDDING_PROVIDER = \"{QDRANT_INDEX_EMBEDDING_PROVIDER}\" in environment.py.",
            stacklevel=2,
        )
