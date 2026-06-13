"""Query embeddings — same provider as environment.py (Gemini or OpenAI)."""

from __future__ import annotations

import os

from environment import Provider, get_llm_config


def embed_query(text: str) -> list[float]:
    config = get_llm_config()
    if config.embedding_provider == Provider.OPENAI:
        return _embed_openai(text)
    return _embed_gemini(text)


def _embed_openai(text: str) -> list[float]:
    from openai import OpenAI

    config = get_llm_config()
    client = OpenAI()
    response = client.embeddings.create(
        model=config.embedding_model,
        input=text,
        dimensions=config.embedding_dimensions,
    )
    return response.data[0].embedding


def _embed_gemini(text: str) -> list[float]:
    from google import genai
    from google.genai import types

    config = get_llm_config()
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY", "").strip())
    response = client.models.embed_content(
        model=config.embedding_model,
        contents=text,
        config=types.EmbedContentConfig(
            output_dimensionality=config.embedding_dimensions,
        ),
    )
    values = list(response.embeddings[0].values)
    if len(values) != config.embedding_dimensions:
        raise RuntimeError(
            f"Expected {config.embedding_dimensions} dimensions, got {len(values)}"
        )
    return values
