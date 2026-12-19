import time
from app.agent import chat

tests = [
    "What is chunking and why is overlap useful?",
    "and what about embeddings?",
    "Make me a quiz with 3 questions about chunking",
    "Summarize the file",
    "What is the capital of France?",
]
for q in tests:
    t = time.time()
    r = chat("demo", q)
    print("Q:", q)
    print("Route:", r["route"], "| Trace:", " > ".join(r["trace"]))
    print("A:", r["answer"])
    print("Sources:", r["sources"])
    print(f"Time: {time.time() - t:.1f}s\n" + "-" * 60)
