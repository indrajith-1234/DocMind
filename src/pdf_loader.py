# src/pdf_loader.py
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from typing import List


def load_pdf(file_path: str) -> List[Document]:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")
    print(f"  Loading: {file_path}")
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    print(f"  → {len(documents)} pages extracted")
    return documents


def load_all_pdfs(data_dir: str) -> List[Document]:
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    all_documents = []
    pdf_files = [f for f in os.listdir(data_dir) if f.endswith(".pdf")]
    if not pdf_files:
        print(f"  ⚠  No PDF files found in '{data_dir}'")
        return all_documents
    print(f"\n📄 Loading {len(pdf_files)} PDF(s) from '{data_dir}'...")
    for filename in pdf_files:
        file_path = os.path.join(data_dir, filename)
        docs = load_pdf(file_path)
        all_documents.extend(docs)
    print(f"\n✅ Total pages loaded: {len(all_documents)}\n")
    return all_documents