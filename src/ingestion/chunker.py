"""
chunker.py
Splits large Document sections into smaller chunks using RecursiveCharacterTextSplitter.
Metadata (source URL, title) is automatically carried forward to every chunk.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(documents: list[Document], chunk_size: int = 800, chunk_overlap: int = 100) -> list[Document]:
    """
    Split a list of Documents into smaller chunks.

    Args:
        documents: List of Documents from the loader.
        chunk_size: Target size of each chunk in characters.
        chunk_overlap: Number of characters to overlap between chunks
                       to avoid losing context at boundaries.

    Returns:
        List of chunked Documents with metadata preserved.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],  # try to split at paragraph → line → word level
    )

    chunks = splitter.split_documents(documents)

    print(f"[chunker] {len(documents)} sections → {len(chunks)} chunks")
    return chunks
