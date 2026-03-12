# config.py
# ─────────────────────────────────────────────────────────────────────────────
# Central configuration for the RAG Q&A System.
# Change values here to tune performance without touching other files.
# ─────────────────────────────────────────────────────────────────────────────

import os
from dotenv import load_dotenv

# Load the .env file so os.getenv() can read OPENAI_API_KEY
load_dotenv()

# ── OpenAI Settings ───────────────────────────────────────────────────────────

# Your OpenAI API key (loaded from .env file — never hardcode it!)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# The model used to GENERATE answers
# Options: "gpt-3.5-turbo" (cheaper), "gpt-4" (smarter but costs more)
LLM_MODEL = "gpt-3.5-turbo"

# The model used to CREATE embeddings (convert text to vectors)
# text-embedding-ada-002 is fast and cost-effective
EMBEDDING_MODEL = "text-embedding-ada-002"

# ── Document Processing Settings ─────────────────────────────────────────────

# How many characters per chunk (try 500–1000)
# Smaller = more precise retrieval | Larger = more context per chunk
CHUNK_SIZE = 500

# How many characters overlap between consecutive chunks
# Overlap prevents answers from being split across chunk boundaries
CHUNK_OVERLAP = 50

# ── Retrieval Settings ────────────────────────────────────────────────────────

# How many chunks to retrieve per question (try 3–6)
# More chunks = more context but higher cost per query
TOP_K_RESULTS = 4

# ── File Paths ────────────────────────────────────────────────────────────────

# Folder where your PDF files are stored
DATA_DIR = "data"

# Folder where ChromaDB persists the vector database on disk
CHROMA_DIR = "embeddings/chroma"
