# src/embeddings.py
# ─────────────────────────────────────────────────────────────────────────────
# Handles everything related to vector embeddings and the ChromaDB vector store.
#
# WHAT are embeddings?
#   An embedding is a list of ~1,536 numbers that represents the *meaning* of
#   a piece of text. Texts with similar meaning produce similar number lists.
#   This lets us search by meaning rather than by exact keyword matching.
#
# WHAT is ChromaDB?
#   A local vector database that stores text chunks + their embedding vectors
#   on disk so we don't need to re-embed documents on every app restart.
# ─────────────────────────────────────────────────────────────────────────────

import os
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from typing import List
from config import OPENAI_API_KEY, EMBEDDING_MODEL, CHROMA_DIR


def get_embeddings_model() -> OpenAIEmbeddings:
    """
    Create and return the OpenAI embeddings object.

    This object is responsible for calling the OpenAI Embeddings API
    to convert text strings into numerical vectors.
    """
    return OpenAIEmbeddings(
        openai_api_key=OPENAI_API_KEY,
        model=EMBEDDING_MODEL,       # "text-embedding-ada-002"
    )


def create_vector_store(chunks: List[Document]) -> Chroma:
    """
    Generate embeddings for all chunks and store them in ChromaDB.

    This function:
      1. Sends each chunk's text to the OpenAI Embeddings API
      2. Receives a vector (list of floats) for each chunk
      3. Stores both the text and vector in ChromaDB on disk

    Call this ONCE after adding new documents. ChromaDB persists data
    to disk so you won't pay for re-embedding on every restart.

    Args:
        chunks: List of text chunk Documents (from text_splitter).

    Returns:
        Chroma vector store object ready for querying.
    """
    print(f"🔢 Generating embeddings for {len(chunks)} chunks...")
    print(f"   Model: {EMBEDDING_MODEL}")
    print(f"   Saving to: {CHROMA_DIR}\n")

    embeddings = get_embeddings_model()

    # Chroma.from_documents() does everything in one call:
    #   - Embeds each chunk via OpenAI API
    #   - Stores text + vector in the local ChromaDB
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,   # Save database to this folder on disk
    )

    # Persist to disk (ensures data survives app restarts)
    vector_store.persist()

    print(f"✅ Vector store created and saved to '{CHROMA_DIR}'\n")
    return vector_store


def load_vector_store() -> Chroma:
    """
    Load an existing ChromaDB vector store from disk.

    Called on app startup when embeddings already exist,
    so we skip the expensive re-embedding step.

    Returns:
        Chroma vector store object ready for querying.

    Raises:
        FileNotFoundError: If CHROMA_DIR does not exist.
    """
    if not os.path.exists(CHROMA_DIR):
        raise FileNotFoundError(
            f"No vector store found at '{CHROMA_DIR}'. "
            "Run 'Process Documents' first to create it."
        )

    print(f"📂 Loading existing vector store from '{CHROMA_DIR}'...")
    embeddings = get_embeddings_model()

    vector_store = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )

    print("✅ Vector store loaded\n")
    return vector_store


def vector_store_exists() -> bool:
    """Check whether a ChromaDB vector store has been created on disk."""
    return os.path.exists(CHROMA_DIR) and len(os.listdir(CHROMA_DIR)) > 0
