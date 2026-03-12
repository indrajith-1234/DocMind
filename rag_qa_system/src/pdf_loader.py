# src/pdf_loader.py
# ─────────────────────────────────────────────────────────────────────────────
# Handles loading PDF files and extracting their text content.
# Uses LangChain's PyPDFLoader which wraps the pypdf library.
# ─────────────────────────────────────────────────────────────────────────────

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.schema import Document
from typing import List


def load_pdf(file_path: str) -> List[Document]:
    """
    Load a single PDF file and return a list of Document objects.

    Each Document contains:
      - page_content : the text extracted from one page
      - metadata     : dict with 'source' (file path) and 'page' (page number)

    Args:
        file_path: Full or relative path to the PDF file.

    Returns:
        List of Document objects, one per page.

    Raises:
        FileNotFoundError: If the PDF does not exist at the given path.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")

    print(f"  Loading: {file_path}")

    # PyPDFLoader reads the binary PDF and extracts text page by page
    loader = PyPDFLoader(file_path)

    # .load() returns a list — one Document per page
    documents = loader.load()

    print(f"  → {len(documents)} pages extracted")
    return documents


def load_all_pdfs(data_dir: str) -> List[Document]:
    """
    Load ALL PDF files found inside a directory.

    Iterates over every file in data_dir, loads each .pdf file,
    and combines them into a single flat list of Documents.

    Args:
        data_dir: Path to the folder containing PDF files.

    Returns:
        Combined list of Document objects from all PDFs.
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    all_documents: List[Document] = []

    pdf_files = [f for f in os.listdir(data_dir) if f.endswith(".pdf")]

    if not pdf_files:
        print(f"  ⚠  No PDF files found in '{data_dir}'")
        return all_documents

    print(f"\n📄 Loading {len(pdf_files)} PDF(s) from '{data_dir}'...")

    for filename in pdf_files:
        file_path = os.path.join(data_dir, filename)
        docs = load_pdf(file_path)
        all_documents.extend(docs)   # Merge into the combined list

    print(f"\n✅ Total pages loaded: {len(all_documents)}\n")
    return all_documents
