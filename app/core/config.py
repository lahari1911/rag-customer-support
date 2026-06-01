from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache


class Settings(BaseSettings):

    # LLM settings
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    groq_api_key: str = Field(default="", env="GROQ_API_KEY")
    llm_model: str = Field(default="llama3-8b-8192", env="LLM_MODEL")
    llm_temperature: float = Field(default=0.2, env="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=1024, env="LLM_MAX_TOKENS")

    # Embedding settings
    embedding_model: str = Field(default="text-embedding-3-small", env="EMBEDDING_MODEL")
    embedding_provider: str = Field(default="local", env="EMBEDDING_PROVIDER")

    # ChromaDB settings
    chroma_persist_dir: str = Field(default="./chroma_db", env="CHROMA_PERSIST_DIR")
    chroma_collection_name: str = Field(default="customer_support_kb", env="CHROMA_COLLECTION_NAME")

    # Document processing
    chunk_size: int = Field(default=800, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, env="CHUNK_OVERLAP")
    pdf_dir: str = Field(default="./data/knowledge_base", env="PDF_DIR")

    # Retrieval
    top_k_results: int = Field(default=4, env="TOP_K_RESULTS")
    confidence_threshold: float = Field(default=0.35, env="CONFIDENCE_THRESHOLD")

    # HITL
    hitl_mode: str = Field(default="mock", env="HITL_MODE")

    # API
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")
    debug: bool = Field(default=True, env="DEBUG")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()