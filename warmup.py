from app.llm import get_llm
from app.vectorstore import get_embeddings

get_embeddings().embed_query("warm up")
print("embeddings ready")
print(get_llm(num_predict=5).invoke("hi").content)
print("llm ready")
