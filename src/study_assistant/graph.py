"""Multi-agent study assistant (LangGraph).

    planner  ->  retriever  ->  writer  ->  reviewer --ok--> END
                                  ^            |
                                  +--feedback--+  (max 2 rewrites, then abstain)

- planner: splits the student's question into focused search queries (LLM).
- retriever: searches the course for each query and builds a numbered source list (no LLM).
- writer: answers only from the sources, citing them as [1], [2] (LLM).
- reviewer: checks citations deterministically, then asks an LLM judge whether every claim is
  supported. If it fails twice, the assistant abstains instead of guessing.
"""
from __future__ import annotations

import json
import re
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from .retrieval import Chunk, CourseIndex

MAX_REWRITES = 2
MIN_SCORE = 1.0  # below this BM25 score the course probably does not cover the question

PLANNER_PROMPT = """You help students search their course notes.
Split the question into 1 to 3 short search queries, one per concept the answer needs.
Reply with a JSON list of strings and nothing else."""

WRITER_PROMPT = """You are a teaching assistant. Answer the student's question using ONLY the numbered sources.
- Cite every sentence with the source number in brackets, e.g. [2].
- Explain simply, as to a first-year student. Keep it under 150 words.
- If the sources do not answer the question, reply exactly: NOT_IN_COURSE"""

JUDGE_PROMPT = """You check answers written for students.
Given the sources and the answer, reply with JSON: {"supported": true|false, "problem": "<short reason or empty>"}.
"supported" is true only if every statement in the answer is backed by the cited source."""

ABSTAIN = ("I could not find this in the course material, so I'd rather not guess. "
           "Try rephrasing, or ask your instructor.")


class StudyState(TypedDict, total=False):
    question: str
    queries: list[str]
    sources: list[dict]
    draft: str
    feedback: str
    rewrites: int
    answer: str
    citations: list[str]
    status: str  # answered | abstained


def parse_json(text: str, default):
    match = re.search(r"(\[.*\]|\{.*\})", text, re.S)
    if not match:
        return default
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return default


def cited_numbers(text: str) -> list[int]:
    return [int(n) for n in re.findall(r"\[(\d+)\]", text)]


def check_citations(draft: str, n_sources: int) -> str:
    """Returns an empty string if citations look right, otherwise the problem."""
    nums = cited_numbers(draft)
    if not nums:
        return "The answer has no citations."
    bad = sorted({n for n in nums if n < 1 or n > n_sources})
    if bad:
        return f"Citations {bad} do not exist; only sources 1..{n_sources} are available."
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", draft.strip()) if len(s.split()) > 3]
    uncited = [s for s in sentences if not cited_numbers(s)]
    if uncited:
        return f"Sentence without citation: '{uncited[0][:80]}'"
    return ""


def build_graph(llm, index: CourseIndex, k_per_query: int = 3, max_sources: int = 5):
    async def planner(state: StudyState):
        msg = await llm.ainvoke([SystemMessage(PLANNER_PROMPT), HumanMessage(state["question"])])
        queries = parse_json(msg.content, [])
        queries = [q for q in queries if isinstance(q, str) and q.strip()][:3] or [state["question"]]
        return {"queries": queries, "rewrites": 0}

    def retriever(state: StudyState):
        best: dict[str, tuple[Chunk, float]] = {}
        for q in [state["question"], *state["queries"]]:
            for chunk, score in index.search(q, k_per_query):
                if chunk.id not in best or score > best[chunk.id][1]:
                    best[chunk.id] = (chunk, score)
        ranked = sorted(best.values(), key=lambda x: x[1], reverse=True)
        ranked = [(c, s) for c, s in ranked if s >= MIN_SCORE][:max_sources]
        return {"sources": [{"n": i + 1, "id": c.id, "title": f"{c.lesson} > {c.section}", "text": c.text,
                             "score": round(s, 2)} for i, (c, s) in enumerate(ranked)]}

    def sources_block(sources):
        return "\n\n".join(f"[{s['n']}] {s['title']}\n{s['text']}" for s in sources)

    async def writer(state: StudyState):
        prompt = f"Sources:\n{sources_block(state['sources'])}\n\nQuestion: {state['question']}"
        if state.get("feedback"):
            prompt += f"\n\nYour previous answer was rejected: {state['feedback']}\nWrite it again."
        msg = await llm.ainvoke([SystemMessage(WRITER_PROMPT), HumanMessage(prompt)])
        return {"draft": msg.content.strip()}

    async def reviewer(state: StudyState):
        draft = state["draft"]
        if "NOT_IN_COURSE" in draft:
            return {"feedback": "NOT_IN_COURSE", "rewrites": MAX_REWRITES}
        problem = check_citations(draft, len(state["sources"]))
        if not problem:
            msg = await llm.ainvoke([SystemMessage(JUDGE_PROMPT),
                                     HumanMessage(f"Sources:\n{sources_block(state['sources'])}\n\nAnswer:\n{draft}")])
            verdict = parse_json(msg.content, {"supported": False, "problem": "judge reply was not JSON"})
            if not verdict.get("supported"):
                problem = verdict.get("problem") or "claim not supported by the sources"
        if problem:
            return {"feedback": problem, "rewrites": state.get("rewrites", 0) + 1}
        used = sorted(set(cited_numbers(draft)))
        return {"answer": draft, "status": "answered", "feedback": "",
                "citations": [state["sources"][n - 1]["id"] for n in used]}

    def abstain(state: StudyState):
        return {"answer": ABSTAIN, "status": "abstained", "citations": []}

    def after_retrieval(state: StudyState):
        return "writer" if state["sources"] else "abstain"

    def after_review(state: StudyState):
        if state.get("status") == "answered":
            return END
        return "writer" if state.get("rewrites", 0) < MAX_REWRITES else "abstain"

    g = StateGraph(StudyState)
    for name, fn in [("planner", planner), ("retriever", retriever), ("writer", writer),
                     ("reviewer", reviewer), ("abstain", abstain)]:
        g.add_node(name, fn)
    g.add_edge(START, "planner")
    g.add_edge("planner", "retriever")
    g.add_conditional_edges("retriever", after_retrieval, {"writer": "writer", "abstain": "abstain"})
    g.add_edge("writer", "reviewer")
    g.add_conditional_edges("reviewer", after_review, {END: END, "writer": "writer", "abstain": "abstain"})
    g.add_edge("abstain", END)
    return g.compile()


async def ask(graph, question: str) -> dict:
    state = await graph.ainvoke({"question": question},
                                config={"run_name": "study-assistant", "tags": ["study-assistant"]})
    return {k: state.get(k) for k in ("answer", "status", "citations", "queries", "rewrites", "sources")}


def make_llm():
    import os

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=os.getenv("LLM_MODEL", "qwen3:4b-instruct"),
                      base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"),
                      api_key=os.getenv("OPENAI_API_KEY", "ollama"), temperature=0)
