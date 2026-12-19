from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "ollama"
    llm_model: str = "qwen2.5:3b-instruct"
    embed_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://localhost:11434"

    chunk_size: int = 800
    chunk_overlap: int = 100
    top_k: int = 3

    enable_reflection: bool = True
    llm_timeout: int = 120

    data_dir: str = "data"
    chroma_dir: str = "chroma_db"


settings = Settings()
