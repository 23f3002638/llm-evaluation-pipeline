import os
from pathlib import Path
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    PROJECT_NAME: str = "LLM Evaluation Pipeline"
    PROJECT_ROOT: Path = Path(__file__).parent.parent

    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

    LLM_MODEL: str = "gpt-4-turbo"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    RELEVANCE_THRESHOLD: float = 0.6
    HALLUCINATION_THRESHOLD: float = 0.3
    COMPLETENESS_THRESHOLD: float = 0.5

    OPENAI_COST_PER_1K_INPUT: float = 0.03
    OPENAI_COST_PER_1K_OUTPUT: float = 0.06
    MAX_LATENCY_MS: float = 5000.0

    DATABASE_URL: str = "sqlite:///./evaluation.db"
    ENABLE_CACHE: bool = True
    CACHE_TTL_SECONDS: int = 3600

    LOG_LEVEL: str = "INFO"
    LOG_FILE: Path = PROJECT_ROOT / "logs" / "evaluation.log"

    BATCH_SIZE: int = 10
    MAX_WORKERS: int = 4
    TIMEOUT_SECONDS: int = 30

    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()
