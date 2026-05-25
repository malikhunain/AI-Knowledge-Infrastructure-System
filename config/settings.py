# /src/config/settings.py
"""
Central configuration management for AKIS
Implements FR-17: Model Switching without code changes
"""
from pydantic_settings import BaseSettings
from typing import Literal, Optional
from pathlib import Path


class Settings(BaseSettings):
    """System-wide configuration"""
    
    # Application
    APP_NAME: str = "AI Knowledge Infrastructure System"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    
    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_WORKERS: int = 4
    
    # Database (PostgreSQL for metadata, users, permissions)
    DATABASE_URL: str = "postgresql+asyncpg://akis:akis@localhost:5432/akis"
    
    # Vector Database (FR-7) - Using Qdrant for production
    VECTOR_DB_TYPE: Literal["qdrant", "chroma", "weaviate"] = "qdrant"
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION: str = "akis_embeddings"
    
    # Legacy ChromaDB support (deprecated)
    CHROMA_HOST: str = "localhost"
    CHROMA_PORT: int = 8001
    CHROMA_PERSIST_DIR: str = "./data/indices/chroma"
    
    # Elasticsearch for keyword search (FR-8)
    ELASTICSEARCH_HOST: str = "localhost"
    ELASTICSEARCH_PORT: int = 9200
    ELASTICSEARCH_INDEX: str = "akis_documents"
    
    # Embedding Model (FR-7)
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384
    
    # LLM Configuration (FR-16, FR-17)
    LLM_PROVIDER: Literal["openai", "anthropic", "local"] = "openai"
    LLM_MODEL: str = "gpt-4-turbo-preview"
    LLM_TEMPERATURE: float = 0.0
    LLM_MAX_TOKENS: int = 2000
    OPENAI_API_KEY: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None
    LOCAL_LLM_URL: Optional[str] = None
    
    # Chunking Configuration (FR-4)
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    CODE_CHUNK_SIZE: int = 1500
    
    # Retrieval Configuration (FR-9)
    TOP_K_VECTOR: int = 10
    TOP_K_KEYWORD: int = 5
    HYBRID_ALPHA: float = 0.5  # Weight for vector vs keyword
    
    # Ingestion (FR-2, FR-3)
    INGESTION_BATCH_SIZE: int = 100
    SYNC_INTERVAL_HOURS: int = 24
    
    # Data Source Credentials (FR-1)
    NOTION_API_KEY: Optional[str] = None
    GOOGLE_CREDENTIALS_PATH: Optional[str] = None
    GITHUB_TOKEN: Optional[str] = None
    
    # Security (FR-18, FR-19, FR-20)
    SECRET_KEY: str = "CHANGE_THIS_IN_PRODUCTION"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    ENCRYPTION_KEY: Optional[str] = None
    ENABLE_AUDIT_LOGGING: bool = True
    
    # Performance (NFR 4.1)
    MAX_CONCURRENT_QUERIES: int = 100
    QUERY_TIMEOUT_SECONDS: int = 30
    
    # Storage Paths
    DATA_DIR: Path = Path("./data")
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    LOGS_DIR: Path = Path("./logs")
    
    # Redis (for Celery task queue)
    REDIS_URL: str = "redis://localhost:6379/0"
    
    # Monitoring
    ENABLE_METRICS: bool = True
    METRICS_PORT: int = 9090
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Dependency injection for settings"""
    return settings


# Ensure directories exist
def init_directories():
    """Create necessary directories if they don't exist"""
    for dir_path in [
        settings.DATA_DIR,
        settings.RAW_DATA_DIR,
        settings.PROCESSED_DATA_DIR,
        settings.LOGS_DIR,
    ]:
        dir_path.mkdir(parents=True, exist_ok=True)


init_directories()