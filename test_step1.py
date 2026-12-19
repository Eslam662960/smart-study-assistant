import time
from langchain_ollama import ChatOllama, OllamaEmbeddings
from app.config import settings

llm = ChatOllama(
    model=settings.llm_model,
    base_url=settings.ollama_base_url,
    temperature=0,
    num_ctx=2048,
    num_predict=100,
)

t = time.time()
print("LLM:", llm.invoke("Say hello in one short sentence").content)
print(f"LLM time: {time.time() - t:.1f}s")

emb = OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_base_url)
t = time.time()
vec = emb.embed_query("hello world")
print("Embedding size:", len(vec))
print(f"Embedding time: {time.time() - t:.1f}s")
