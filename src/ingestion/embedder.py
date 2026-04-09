"""
embedder.py
Sets up the embedding model.
Uses OpenAI-compatible embeddings pointed at OpenRouter's base URL.
"""

import os
from langchain_openai import OpenAIEmbeddings


def get_embedder() -> OpenAIEmbeddings:
    """
    Returns an OpenAIEmbeddings instance configured for OpenRouter.
    Reads OPENROUTER_API_KEY and EMBEDDING_MODEL from environment variables.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    model = os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is not set in environment variables.")

    embedder = OpenAIEmbeddings(
        model=model,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )

    print(f"[embedder] Using model: {model}")
    return embedder
