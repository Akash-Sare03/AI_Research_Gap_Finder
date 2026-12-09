import os
import secrets
import tempfile
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Suppress telemetry and thread pool hangs
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONUNBUFFERED"] = "1"


def _load_or_create_secret_key(data_dir: str) -> str:
    """
    Resolve SECRET_KEY from environment without embedding a hardcoded fallback in source code.
    Locally persists a generated random secret in a gitignored data directory so sessions survive restarts.
    """
    env_key = os.getenv("SECRET_KEY", "").strip()
    if env_key:
        return env_key

    secret_file = Path(data_dir) / ".secret_key"
    try:
        if secret_file.exists():
            stored = secret_file.read_text(encoding="utf-8").strip()
            if len(stored) >= 32:
                return stored
        secret_file.parent.mkdir(parents=True, exist_ok=True)
        generated = secrets.token_urlsafe(48)
        secret_file.write_text(generated, encoding="utf-8")
        try:
            os.chmod(secret_file, 0o600)
        except Exception:
            pass
        return generated
    except Exception:
        return secrets.token_urlsafe(48)


class Config:
    """Application configuration."""

    # Groq LLM Configuration
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq")
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b")

    # Hugging Face Embedding Configuration
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "384"))

    # Chunking Configuration
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # Retrieval Configuration
    TOP_K: int = int(os.getenv("TOP_K", "10"))
    HYBRID_WEIGHT_SEMANTIC: float = float(os.getenv("HYBRID_WEIGHT_SEMANTIC", "0.7"))
    HYBRID_WEIGHT_KEYWORD: float = float(os.getenv("HYBRID_WEIGHT_KEYWORD", "0.3"))

    # Base Project Directory
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    # Serverless Environment Detection (e.g. Vercel)
    IS_SERVERLESS: bool = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
    _TMP_BASE: str = tempfile.gettempdir()

    # Chroma DB
    VECTOR_DB_PATH: str = os.getenv(
        "VECTOR_DB_PATH",
        os.path.join(_TMP_BASE, "vectorstore") if IS_SERVERLESS else os.path.join(BASE_DIR, "data", "vectorstore"),
    )

    # Data Directory
    DATA_DIR: str = os.getenv("DATA_DIR", os.path.join(_TMP_BASE, "data") if IS_SERVERLESS else os.path.join(BASE_DIR, "data"))
    UPLOAD_DIR: str = os.getenv(
        "UPLOAD_DIR",
        os.path.join(_TMP_BASE, "uploaded_papers") if IS_SERVERLESS else os.path.join(BASE_DIR, "data", "uploaded_papers"),
    )
    CACHE_DIR: str = os.getenv(
        "CACHE_DIR",
        os.path.join(_TMP_BASE, "cache") if IS_SERVERLESS else os.path.join(BASE_DIR, "backend", "cache"),
    )

    # Authentication & Security
    SECRET_KEY: str = _load_or_create_secret_key(DATA_DIR)
    SESSION_EXPIRE_DAYS: int = int(os.getenv("SESSION_EXPIRE_DAYS", "7"))
    CONTAINER_STARTED_AT: int = int(time.time())
    CONTAINER_IDLE_TTL_SECONDS: int = int(
        os.getenv("CONTAINER_IDLE_TTL_SECONDS", "300" if IS_SERVERLESS else str(SESSION_EXPIRE_DAYS * 86400))
    )
    REQUEST_TIMEOUT_SECONDS: int = int(
        os.getenv("REQUEST_TIMEOUT_SECONDS", "58" if IS_SERVERLESS else "180")
    )
    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", os.getenv("MAX_FILE_SIZE_MB", "50")))

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def validate(cls) -> bool:
        """Validate required configuration."""
        return True
