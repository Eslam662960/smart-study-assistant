from langchain_ollama import ChatOllama

from app.config import settings


def get_llm(temperature: float = 0.0, num_predict: int = 400) -> ChatOllama:
    """Single place to create the LLM, so the provider can be swapped from .env."""
    if settings.llm_provider == "ollama":
        return ChatOllama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=temperature,
            num_ctx=4096,
            num_predict=num_predict,
            client_kwargs={"timeout": settings.llm_timeout},
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")
