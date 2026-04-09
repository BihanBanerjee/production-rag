"""
ingest.py
Main ingestion script — wires together loader → chunker → embedder → Qdrant.
Run this once to populate the vector store before starting the API.

Usage:
    uv run python -m src.ingestion.ingest
"""

import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_qdrant import QdrantVectorStore

from src.ingestion.loader import load_docs
from src.ingestion.chunker import chunk_documents
from src.ingestion.embedder import get_embedder

load_dotenv()

DOCS_PATH = os.getenv("DOCS_PATH", "../../data/langchain_langgraph_docs.txt")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "langchain_docs")


def run_ingestion():
    print("=" * 50)
    print("Starting ingestion pipeline...")
    print("=" * 50)

    # Step 1: Load
    documents = load_docs(DOCS_PATH)

    # Step 2: Chunk
    chunks = chunk_documents(documents)

    # Step 3: Set up embedder
    embedder = get_embedder()

    # Step 4: Set up Qdrant collection
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60)

    # Determine vector size from the embedding model
    sample_vector = embedder.embed_query("sample")
    vector_size = len(sample_vector)
    print(f"[ingest] Vector size: {vector_size}")

    # Create collection if it doesn't exist
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        print(f"[ingest] Created Qdrant collection: {COLLECTION_NAME}")
    else:
        print(f"[ingest] Collection already exists: {COLLECTION_NAME}")

    # Step 5: Embed + store
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embedder,
    )

    # Add in batches to avoid overwhelming the API
    batch_size = 25
    total = len(chunks)
    for i in range(0, total, batch_size):
        batch = chunks[i : i + batch_size]
        vector_store.add_documents(batch)
        print(f"[ingest] Stored {min(i + batch_size, total)}/{total} chunks")

    print("=" * 50)
    print(f"Ingestion complete. {total} chunks stored in Qdrant.")
    print("=" * 50)


if __name__ == "__main__":
    run_ingestion()
