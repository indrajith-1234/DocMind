# src/text_splitter.py
# ─────────────────────────────────────────────────────────────────────────────
# Splits long documents into smaller, overlapping chunks.
#
# WHY split?
#   - Language models have a token/character limit per request.
#   - Smaller chunks improve the precision of semantic search.
#   - Overlapping chunks ensure sentences split at boundaries are still found.
# ─────────────────────────────────────────────────────────────────────────────

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from typing import List
from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split a list of Document objects into smaller overlapping chunks.

    RecursiveCharacterTextSplitter tries to split at natural boundaries
    in this priority order:
        1. Paragraph breaks  (\\n\\n)
        2. Line breaks       (\\n)
        3. Sentence endings  ('. ')
        4. Word boundaries   (' ')
        5. Characters        (last resort)

    This keeps chunks as semantically meaningful as possible.

    Args:
        documents: List of Document objects (e.g. from pdf_loader).

    Returns:
        List of smaller Document chunks with preserved metadata.
    """
    print(f"✂️  Splitting {len(documents)} pages into chunks...")
    print(f"   Chunk size: {CHUNK_SIZE} chars | Overlap: {CHUNK_OVERLAP} chars")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,        # Measure length in characters (not tokens)
        add_start_index=True,       # Records character offset in metadata
    )

    # split_documents preserves the metadata (source, page) from each Document
    chunks = splitter.split_documents(documents)

    print(f"✅ Created {len(chunks)} chunks\n")

    # Preview the first chunk so the developer can verify output
    if chunks:
        sample = chunks[0].page_content[:120].replace("\n", " ")
        print(f"   Sample chunk 1: \"{sample}...\"\n")

    return chunks
