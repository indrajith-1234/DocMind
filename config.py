# config.py
import os
from dotenv import load_dotenv

load_dotenv()

# ── Groq Settings ─────────────────────────────────────────────
GROQ_API_KEY    = os.getenv("GROQ_API_KEY")

# ── Document Processing ───────────────────────────────────────
CHUNK_SIZE      = 5000  # Very large — fits entire pages
CHUNK_OVERLAP   = 450
TOP_K_RESULTS   = 20    # Retrieve more chunks = see more students

# ── Paths ─────────────────────────────────────────────────────
DATA_DIR        = "data"
CHROMA_DIR      = "embeddings/chroma"