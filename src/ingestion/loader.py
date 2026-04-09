"""
loader.py
Reads the raw docs file and parses it into LangChain Document objects.

IMPORTANT — Parsing strategy:
The file has 1,777 lines starting with `# ` but only ~800 are real doc sections.
The rest are Python/bash comments inside code blocks (e.g. `# Create two test users`).

A real doc section ALWAYS follows this exact pattern:
    # Section Title
    Source: https://docs.langchain.com/...

So we split ONLY on `# Title` lines that are immediately followed by a `Source:` URL.
This gives us ~800 clean Documents, each with a citation URL in metadata.
"""

import re
from pathlib import Path
from langchain_core.documents import Document


def load_docs(file_path: str) -> list[Document]:
    """
    Parse the llms-full.txt file into a list of Documents.
    Only splits on real doc section boundaries (# Title + Source: URL pattern).
    The Source URL becomes citation metadata on every Document.
    """
    text = Path(file_path).read_text(encoding="utf-8")

    # Split ONLY on real section boundaries:
    # a `# Heading` line immediately followed (within 1 blank line) by `Source: https://`
    raw_sections = re.split(r"(?=^# .+\nSource: https://)", text, flags=re.MULTILINE)

    documents = []
    for section in raw_sections:
        section = section.strip()
        if not section:
            continue

        # Only keep sections that actually have a Source URL (real doc sections)
        source_match = re.search(r"^Source:\s*(https?://\S+)", section, re.MULTILINE)
        if not source_match:
            continue

        source_url = source_match.group(1)

        # Extract the heading as the title
        title_match = re.match(r"^# (.+)", section)
        title = title_match.group(1).strip() if title_match else "Untitled"

        documents.append(
            Document(
                page_content=section,
                metadata={
                    "source": source_url,
                    "title": title,
                },
            )
        )

    print(f"[loader] Parsed {len(documents)} sections from {file_path}")
    return documents
