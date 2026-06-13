"""Shared paths and helpers for OpenAI on-demand embedding pipeline."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

_PKG_DIR = Path(__file__).resolve().parent
ROOT = _PKG_DIR.parents[2]

load_dotenv(ROOT / ".env")


def resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


DEFAULT_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
DEFAULT_DIMENSIONS = int(os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "1536"))

# Legacy path name kept so existing openai_embedding_batch_input.jsonl still works
EMBEDDING_INPUT_FILE = resolve_path(
    os.getenv(
        "OPENAI_EMBEDDING_INPUT_FILE",
        os.getenv("OPENAI_BATCH_INPUT_FILE", "data/processed/openai_embedding_batch_input.jsonl"),
    )
)
EMBEDDING_MANIFEST_FILE = resolve_path(
    os.getenv(
        "OPENAI_EMBEDDING_MANIFEST_FILE",
        os.getenv("OPENAI_BATCH_MANIFEST_FILE", "data/processed/openai_embedding_batch_manifest.jsonl"),
    )
)
EMBEDDING_VECTORS_FILE = resolve_path(
    os.getenv("OPENAI_EMBEDDING_VECTORS_FILE", "data/processed/openai_embedding_vectors.jsonl")
)
EMBED_CHECKPOINT_FILE = resolve_path(
    os.getenv("OPENAI_EMBED_CHECKPOINT_FILE", "data/processed/openai_embed_checkpoint.json")
)


def get_openai_client():
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in .env")
    return OpenAI(api_key=api_key)


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)
