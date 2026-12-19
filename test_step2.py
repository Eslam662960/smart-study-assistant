import time
from app.ingestion import ingest_folder
from app.vectorstore import get_retriever

t = time.time()
print("Ingest:", ingest_folder())
print(f"Ingest time: {time.time() - t:.1f}s\n")

retriever = get_retriever()
for q in ["What is chunking and why is overlap useful?", "What is ChromaDB used for?"]:
    print("Q:", q)
    for doc in retriever.invoke(q):
        print(f"  - [{doc.metadata['source']} p.{doc.metadata['page']}] {doc.page_content[:90]!r}")
    print()
