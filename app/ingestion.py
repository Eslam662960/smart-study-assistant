from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.vectorstore import get_vectorstore, delete_source

SUPPORTED = {".pdf", ".txt", ".md"}


def load_file(path: Path):
    ext = path.suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(str(path))
    elif ext in (".txt", ".md"):
        loader = TextLoader(str(path), encoding="utf-8-sig")
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    docs = loader.load()
    for d in docs:
        d.metadata["source"] = path.name
        # PyPDF pages start at 0; make them human-friendly (start at 1)
        d.metadata["page"] = int(d.metadata.get("page", 0)) + 1
    return docs


def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    return splitter.split_documents(docs)


def ingest_file(path: Path) -> dict:
    path = Path(path)
    docs = load_file(path)
    chunks = split_docs(docs)
    if not chunks:
        raise ValueError("No text could be extracted (scanned PDF?).")

    delete_source(path.name)
    get_vectorstore().add_documents(chunks)
    return {"file": path.name, "pages": len(docs), "chunks": len(chunks)}


def ingest_folder(folder: str | None = None) -> list[dict]:
    folder = Path(folder or settings.data_dir)
    results = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in SUPPORTED:
            results.append(ingest_file(p))
    return results

