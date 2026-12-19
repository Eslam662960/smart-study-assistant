import logging
from pathlib import Path

import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agent import SESSIONS, chat
from app.config import settings
from app.ingestion import SUPPORTED, ingest_file
from app.vectorstore import get_vectorstore

log = logging.getLogger("study-assistant")
logging.basicConfig(level=logging.INFO)

MAX_UPLOAD_MB = 20
DATA_DIR = Path(settings.data_dir)
DATA_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Smart Study Assistant", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Schemas ----------
class ChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    route: str | None = None
    trace: list[str] = []


# ---------- Helpers ----------
def _has_model(installed: list[str], wanted: str) -> bool:
    """Ollama lists 'name:tag'. 'nomic-embed-text' matches 'nomic-embed-text:latest'."""
    return any(n == wanted or n.split(":")[0] == wanted for n in installed)


# ---------- Endpoints ----------
@app.get("/health")
def health():
    info = {"status": "ok", "ollama": False, "llm_ready": False, "embed_ready": False, "indexed_chunks": 0}
    try:
        r = requests.get(f"{settings.ollama_base_url}/api/tags", timeout=3)
        r.raise_for_status()
        names = [m["name"] for m in r.json().get("models", [])]
        info["ollama"] = True
        info["llm_ready"] = _has_model(names, settings.llm_model)
        info["embed_ready"] = _has_model(names, settings.embed_model)
    except Exception as e:
        info["status"] = "degraded"
        info["error"] = f"Ollama is not reachable: {e.__class__.__name__}"
        return info

    try:
        info["indexed_chunks"] = get_vectorstore()._collection.count()
    except Exception:
        pass

    if not (info["llm_ready"] and info["embed_ready"]):
        info["status"] = "degraded"
        info["error"] = "A required model is not pulled in Ollama."
    return info


@app.post("/upload")
def upload(files: list[UploadFile] = File(...)):
    results = []
    for f in files:
        name = Path(f.filename or "").name          # strip any path -> safe file name
        ext = Path(name).suffix.lower()
        if not name or ext not in SUPPORTED:
            results.append({"file": name or "?", "status": "rejected",
                            "error": f"Unsupported type. Allowed: {', '.join(sorted(SUPPORTED))}"})
            continue

        content = f.file.read()
        if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
            results.append({"file": name, "status": "rejected",
                            "error": f"File is larger than {MAX_UPLOAD_MB} MB"})
            continue

        dest = DATA_DIR / name
        dest.write_bytes(content)
        try:
            info = ingest_file(dest)
            results.append({"status": "indexed", **info})
        except ValueError as e:                       # e.g. scanned PDF with no text
            dest.unlink(missing_ok=True)
            results.append({"file": name, "status": "failed", "error": str(e)})
        except Exception as e:
            log.exception("Ingestion failed for %s", name)
            dest.unlink(missing_ok=True)
            results.append({"file": name, "status": "failed",
                            "error": f"Ingestion failed (is Ollama running?): {e.__class__.__name__}"})

    if results and all(r["status"] != "indexed" for r in results):
        raise HTTPException(status_code=400, detail=results)
    return {"results": results}


@app.get("/files")
def list_files():
    files = sorted(p.name for p in DATA_DIR.iterdir() if p.suffix.lower() in SUPPORTED)
    return {"files": files}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")
    try:
        return chat(req.session_id, question)
    except RuntimeError as e:                         # Ollama down / timeout / retrieval failure
        log.error("Agent error: %s", e)
        raise HTTPException(status_code=503, detail=str(e))
    except Exception:
        log.exception("Unexpected error in /chat")
        raise HTTPException(status_code=500, detail="Unexpected server error.")


@app.delete("/session/{session_id}")
def reset_session(session_id: str):
    SESSIONS.pop(session_id, None)
    return {"status": "cleared", "session_id": session_id}
