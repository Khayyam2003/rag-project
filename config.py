"""
Central configuration for the RAG system.
Change values here (or override with a .env file) to tune the pipeline
without touching pipeline code.
"""
import os
from dotenv import load_dotenv

load_dotenv()  # loads variables from a .env file if present

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = os.getenv("RAG_DATA_DIR", "data")
CHROMA_DB_DIR = os.getenv("RAG_CHROMA_DIR", "chroma_db")
COLLECTION_NAME = os.getenv("RAG_COLLECTION", "documents")

# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------
# all-MiniLM-L6-v2: 384-dim, ~80MB, runs on CPU in real time, no API cost.
# Swap to "BAAI/bge-small-en-v1.5" or "text-embedding-3-small" (OpenAI) if
# you want higher retrieval quality at the cost of speed / API dependency.
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "800"))       # characters
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "120"))  # characters

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K = int(os.getenv("RAG_TOP_K", "4"))

# ---------------------------------------------------------------------------
# LLM provider: "openai", "groq", or "ollama"
# ---------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("RAG_LLM_PROVIDER", "groq")  # groq = free API, fast, no local install

# OpenAI settings (used only if LLM_PROVIDER == "openai")
OPENAI_MODEL = os.getenv("RAG_OPENAI_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Groq settings (used only if LLM_PROVIDER == "groq")
# Get a free key at https://console.groq.com/keys
GROQ_MODEL = os.getenv("RAG_GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Ollama settings (used only if LLM_PROVIDER == "ollama")
OLLAMA_MODEL = os.getenv("RAG_OLLAMA_MODEL", "llama3.2")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

GENERATION_TEMPERATURE = float(os.getenv("RAG_TEMPERATURE", "0.2"))
MAX_OUTPUT_TOKENS = int(os.getenv("RAG_MAX_TOKENS", "600"))
