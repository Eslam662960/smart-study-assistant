from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from app.config import settings


def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=settings.embed_model,
        base_url=settings.ollama_base_url,
    )


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name="study_docs",
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_dir,
    )


def get_retriever():
    return get_vectorstore().as_retriever(search_kwargs={"k": settings.top_k})


def delete_source(source_name: str) -> None:
    """Remove old chunks of a file so re-uploading does not create duplicates."""
    get_vectorstore()._collection.delete(where={"source": source_name})
