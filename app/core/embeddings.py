from functools import lru_cache
from loguru import logger
from app.core.config import get_settings

settings = get_settings()


@lru_cache()
def get_embedding_model():
    provider = settings.embedding_provider.lower()

    if provider == "openai":
        return _get_openai_embeddings()
    elif provider == "local":
        return _get_local_embeddings()
    else:
        raise ValueError(f"Unknown provider: {provider}")


def _get_openai_embeddings():
    from langchain_openai import OpenAIEmbeddings
    logger.info(f"Loading OpenAI embeddings: {settings.embedding_model}")
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        openai_api_key=settings.openai_api_key,
    )


def _get_local_embeddings():
    from langchain_community.embeddings import HuggingFaceEmbeddings
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    logger.info(f"Loading local embeddings: {model_name}")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )