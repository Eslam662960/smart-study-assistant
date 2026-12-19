import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.config import settings
from app.llm import get_llm
from app.prompts import (
    NOT_FOUND_MSG,
    OUT_OF_SCOPE_MSG,
    REFLECT_PROMPT,
    ROUTER_PROMPT,
)
from app.tools import quiz_answer, rag_answer, summary_answer

MAX_RETRIES = 1      # reflection can trigger at most one regeneration
MAX_HISTORY = 6      # messages kept per session


# ---------- Structured outputs (Pydantic) ----------
class RouteDecision(BaseModel):
    route: Literal["qa", "quiz", "summary", "out_of_scope"]
    topic: str = Field(default="", description="Topic requested for quiz/summary, if any")
    num_questions: int = Field(default=5, description="Number of quiz questions requested")


class Verdict(BaseModel):
    grounded: bool = Field(description="True only if every claim is supported by the context")
    issue: str = Field(default="", description="Which claim is unsupported, if any")


# ---------- Graph state ----------
class AgentState(TypedDict, total=False):
    question: str
    history: list
    route: str
    topic: str
    num_questions: int
    answer: str
    sources: list
    context: str
    feedback: str
    retries: int
    grounded: bool
    trace: Annotated[list, operator.add]


# ---------- Nodes ----------
def router_node(state: AgentState) -> dict:
    try:
        decision = (
            get_llm(num_predict=120)
            .with_structured_output(RouteDecision)
            .invoke([("system", ROUTER_PROMPT), ("human", state["question"])])
        )
    except Exception:
        decision = None
    if decision is None:                      # safe fallback
        decision = RouteDecision(route="qa")
    return {
        "route": decision.route,
        "topic": decision.topic,
        "num_questions": decision.num_questions,
        "trace": [f"router -> {decision.route}"],
    }


def qa_node(state: AgentState) -> dict:
    r = rag_answer(
        state["question"],
        history=state.get("history"),
        feedback=state.get("feedback", ""),
    )
    return {**r, "trace": ["qa"]}


def quiz_node(state: AgentState) -> dict:
    r = quiz_answer(state.get("topic", ""), state.get("num_questions", 5))
    return {**r, "trace": ["quiz_tool"]}


def summary_node(state: AgentState) -> dict:
    r = summary_answer(state.get("topic", ""))
    return {**r, "trace": ["summary_tool"]}


def out_of_scope_node(state: AgentState) -> dict:
    return {"answer": OUT_OF_SCOPE_MSG, "sources": [], "context": "", "trace": ["out_of_scope"]}


def reflect_node(state: AgentState) -> dict:
    """Self-reflection: a second LLM call checks the answer against the context."""
    if state["answer"] == NOT_FOUND_MSG or not state.get("context"):
        return {"grounded": True, "trace": ["reflect: skipped"]}
    try:
        verdict = (
            get_llm(num_predict=120)
            .with_structured_output(Verdict)
            .invoke(REFLECT_PROMPT.format(context=state["context"], answer=state["answer"]))
        )
    except Exception:
        verdict = None
    if verdict is None or verdict.grounded:
        return {"grounded": True, "trace": ["reflect: grounded"]}
    return {
        "grounded": False,
        "feedback": verdict.issue or "Some claims are not supported by the context.",
        "retries": state.get("retries", 0) + 1,
        "trace": [f"reflect: NOT grounded ({verdict.issue})"],
    }


# ---------- Conditional edges ----------
def pick_route(state: AgentState) -> str:
    return state["route"]


def after_qa(state: AgentState) -> str:
    return "reflect" if settings.enable_reflection else END


def after_reflect(state: AgentState) -> str:
    if not state.get("grounded", True) and state.get("retries", 0) <= MAX_RETRIES:
        return "qa"
    return END


# ---------- Build the graph ----------
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("router", router_node)
    g.add_node("qa", qa_node)
    g.add_node("quiz", quiz_node)
    g.add_node("summary", summary_node)
    g.add_node("out_of_scope", out_of_scope_node)
    g.add_node("reflect", reflect_node)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router",
        pick_route,
        {"qa": "qa", "quiz": "quiz", "summary": "summary", "out_of_scope": "out_of_scope"},
    )
    g.add_conditional_edges("qa", after_qa, {"reflect": "reflect", END: END})
    g.add_conditional_edges("reflect", after_reflect, {"qa": "qa", END: END})
    g.add_edge("quiz", END)
    g.add_edge("summary", END)
    g.add_edge("out_of_scope", END)
    return g.compile()


graph = build_graph()

# ---------- Conversation memory (per session) ----------
SESSIONS: dict[str, list] = {}


def chat(session_id: str, question: str) -> dict:
    history = SESSIONS.setdefault(session_id, [])
    result = graph.invoke(
        {
            "question": question,
            "history": history[-MAX_HISTORY:],
            "retries": 0,
            "feedback": "",
            "trace": [],
        }
    )
    history.append(HumanMessage(question))
    history.append(AIMessage(result["answer"][:600]))
    return {
        "answer": result["answer"],
        "sources": result.get("sources", []),
        "route": result.get("route"),
        "trace": result.get("trace", []),
    }
