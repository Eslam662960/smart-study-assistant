import time
from app.ingestion import ingest_folder
from app.tools import rag_answer

print("Ingest:", ingest_folder(), "\n")

questions = [
    "What is chunking and why is overlap useful?",
    "ايه هي الـ embeddings؟",
    "What is the capital of France?",
]
for q in questions:
    t = time.time()
    r = rag_answer(q)
    print("Q:", q)
    print("A:", r["answer"])
    print("Sources:", r["sources"])
    print(f"Time: {time.time() - t:.1f}s\n" + "-" * 50)
