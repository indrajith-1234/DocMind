# src/embeddings.py
import os
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from typing import List
from config import CHROMA_DIR


def get_embeddings_model():
    """Use local Ollama embeddings — no API key needed!"""
    return OllamaEmbeddings(model="nomic-embed-text")


def create_vector_store(chunks: List[Document]) -> Chroma:
    print(f"🔢 Generating embeddings for {len(chunks)} chunks...")
    embeddings = get_embeddings_model()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    vector_store.persist()
    print(f"✅ Vector store saved to '{CHROMA_DIR}'")
    return vector_store


def load_vector_store() -> Chroma:
    if not os.path.exists(CHROMA_DIR):
        raise FileNotFoundError(
            f"No vector store found at '{CHROMA_DIR}'. "
            "Click 'Process Documents' first."
        )
    print(f"📂 Loading vector store from '{CHROMA_DIR}'...")
    embeddings = get_embeddings_model()
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )


def vector_store_exists() -> bool:
    return os.path.exists(CHROMA_DIR) and len(os.listdir(CHROMA_DIR)) > 0