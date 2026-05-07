import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

# ── LLM (DeepSeek by default, OpenAI-compatible) ──────
LLM_API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-your-api-key")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

# ── Embedding (Ollama, OpenAI-compatible) ──────────────
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "ollama")  # "ollama" or "openai"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "http://localhost:11434/v1")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "ollama")    # Ollama doesn't require a real key

# ── Vector Store ──────────────────────────────────────
CHROMA_PERSIST_DIR = str(DATA_DIR / "chroma_db")

# ── SQLite Knowledge Base ────────────────────────────
DATABASE_URL = f"sqlite:///{DATA_DIR / 'knowledge.db'}"

# ── Chunking ──────────────────────────────────────────
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ── Agent ─────────────────────────────────────────────
MAX_AGENT_ITERATIONS = 5
