from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool

from app.llm import get_llm
from app.prompts import (
    NOT_FOUND_MSG,
    NOT_FOUND_TOKEN,
    QUIZ_PROMPT,
    RAG_SYSTEM_PROMPT,
    SUMMARY_PROMPT,
)
from app.vectorstore import get_retriever, get_vectorstore


def format_docs(docs) -> str:
    return "\n\n".join(
        f"[{d.metadata.get('source')} p.{d.metadata.get('page')}]\n{d.page_content}"
        for d in docs
    )


def extract_sources(docs) -> list[str]:
    seen, out = set(), []
    for d in docs:
        ref = f"{d.metadata.get('source')} p.{d.metadata.get('page')}"
        if ref not in seen:
            seen.add(ref)
            out.append(ref)
    return out


def _not_found() -> dict:
    return {"answer": NOT_FOUND_MSG, "sources": [], "context": ""}


def rag_answer(question: str, history: list | None = None, feedback: str = "") -> dict:
    """Retrieve relevant chunks, then answer strictly from them."""
    try:
        docs = get_retriever().invoke(question)
    except Exception as e:
        raise RuntimeError(f"Retrieval failed (is Ollama running?): {e}") from e
    if not docs:
        return _not_found()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            MessagesPlaceholder("history", optional=True),
            ("human", "{question}"),
        ]
    )
    chain = prompt | get_llm() | StrOutputParser()

    context = format_docs(docs)
    q = question
    if feedback:
        q += (
            "\n\n(Your previous answer was rejected by a fact-checker: "
            f"{feedback} Rewrite it using ONLY the CONTEXT.)"
        )
    try:
        answer = chain.invoke({"context": context, "question": q, "history": history or []})
    except Exception as e:
        raise RuntimeError(f"LLM call failed: {e}") from e

    answer = answer.strip()
    if NOT_FOUND_TOKEN in answer:
        return _not_found()
    return {"answer": answer, "sources": extract_sources(docs), "context": context}


def _generate(prompt_template: str, query: str, k: int, **fmt) -> dict:
    try:
        docs = get_vectorstore().similarity_search(query, k=k)
    except Exception as e:
        raise RuntimeError(f"Retrieval failed (is Ollama running?): {e}") from e
    if not docs:
        return _not_found()

    context = format_docs(docs)
    system = prompt_template.format(context=context, **fmt)
    try:
        out = get_llm(num_predict=700).invoke(
            [("system", system), ("human", "Go ahead.")]
        ).content.strip()
    except Exception as e:
        raise RuntimeError(f"LLM call failed: {e}") from e

    if NOT_FOUND_TOKEN in out:
        return _not_found()
    return {"answer": out, "sources": extract_sources(docs), "context": context}


def quiz_answer(topic: str = "", n: int = 5) -> dict:
    n = max(1, min(int(n or 5), 10))
    return _generate(QUIZ_PROMPT, topic or "key concepts and definitions", k=6, n=n)


def summary_answer(topic: str = "") -> dict:
    return _generate(SUMMARY_PROMPT, topic or "main topics and key ideas", k=8)


@tool
def rag_tool(question: str) -> str:
    """Answer a question about the student's uploaded lecture files."""
    r = rag_answer(question)
    return f"{r['answer']}\n\nSources: {', '.join(r['sources'])}"


@tool
def quiz_tool(topic: str = "", num_questions: int = 5) -> str:
    """Generate a multiple-choice quiz from the uploaded files."""
    return quiz_answer(topic, num_questions)["answer"]


@tool
def summary_tool(topic: str = "") -> str:
    """Summarize the uploaded files, optionally focused on a topic."""
    return summary_answer(topic)["answer"]
