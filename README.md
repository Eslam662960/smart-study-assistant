# Smart Study Assistant (AI Agents Lab)

A web app where a student uploads lecture files (PDF / TXT / MD) and chats with an AI agent that answers
**only from those files**, with citations (file name + page). The agent also generates quizzes and summaries.
Everything runs locally with **Ollama**, so no API keys are needed.

## Features
- **RAG pipeline**: load, chunk, embed, store in ChromaDB, retrieve, grounded answer with sources
- **LangGraph agent**: router (structured output), tool nodes, self-reflection, per-session memory
- **FastAPI backend** with error handling and a `/health` check
- **Streamlit UI**: upload, chat, sources, and an agent trace for every answer

## Architecture

    Streamlit UI (ui.py)
          |
          v
    FastAPI (app/main.py)  -->  LangGraph agent (app/agent.py)
                                     |
                              Router (Pydantic structured output)
                      +--------+-----+-------+--------------+
                      v        v             v              v
                     qa      quiz         summary     out_of_scope
                      |
                      v
                  Reflection (is the answer grounded in the context?)
                      |  no -> retry qa once
                      v
                    Answer + sources

    Ingestion: load -> RecursiveCharacterTextSplitter -> OllamaEmbeddings -> ChromaDB (persisted)

| File | Role |
|---|---|
| `app/config.py` | Settings loaded from `.env` |
| `app/llm.py` | LLM factory (provider selected by config) |
| `app/prompts.py` | System prompts (RAG, router, quiz, summary, reflection) |
| `app/ingestion.py` | Loading and chunking files |
| `app/vectorstore.py` | ChromaDB and embeddings |
| `app/tools.py` | RAG, quiz and summary tools |
| `app/agent.py` | LangGraph workflow and conversation memory |
| `app/main.py` | FastAPI endpoints |
| `ui.py` | Streamlit interface |

## Requirements
- Python 3.10+
- [Ollama](https://ollama.com) installed and running

## Setup

    ollama pull qwen2.5:3b-instruct
    ollama pull nomic-embed-text

    python -m venv venv
    venv\Scripts\activate          (Linux/Mac: source venv/bin/activate)
    pip install -r requirements.txt

The `.env` file is included. Its content:

    LLM_PROVIDER=ollama
    LLM_MODEL=qwen2.5:3b-instruct
    EMBED_MODEL=nomic-embed-text
    OLLAMA_BASE_URL=http://localhost:11434
    CHUNK_SIZE=800
    CHUNK_OVERLAP=100
    TOP_K=3
    ENABLE_REFLECTION=true
    LLM_TIMEOUT=120

## Run

Terminal 1 (backend):

    python -m uvicorn app.main:app --port 8000

Terminal 2 (UI):

    python -m streamlit run ui.py

Open http://localhost:8501, upload a PDF from the sidebar, click **Index files**, then ask questions.
API docs: http://localhost:8000/docs

## Example prompts
- A question about the lecture content (route: `qa`)
- "Make me a quiz with 5 questions about ..." (route: `quiz`)
- "Summarize the file" (route: `summary`)
- "What is the capital of France?" (route: `out_of_scope`, refused politely)

## Configuration notes
- `ENABLE_REFLECTION=false` skips the fact-check step to answer faster on slow machines.
- Use a smaller model (e.g. `llama3.2:1b`) if inference is slow, by changing `LLM_MODEL`.
- Scanned (image-only) PDFs are not supported because there is no OCR.

## Troubleshooting
- `Backend is not running`: start the FastAPI server first.
- `503` on `/chat`: Ollama is stopped or the model is not pulled. Check `GET /health`.

## Screenshot

![App screenshot](ScreenShots/app.png)
