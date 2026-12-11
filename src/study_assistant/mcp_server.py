"""MCP server: lets any MCP client (Claude Desktop, an IDE, another agent) search the course
or ask the full multi-agent assistant.

    python -m study_assistant.mcp_server
"""
from __future__ import annotations

import os

from mcp.server.fastmcp import FastMCP

from .retrieval import CourseIndex, load_course

server = FastMCP("study-assistant", instructions="Search the course notes and answer student questions with citations.")
_index = CourseIndex(load_course())
_graph = None


@server.tool()
def search_course(query: str, k: int = 4) -> list[dict]:
    """Search the course notes. Returns the best sections with their ids and a relevance score."""
    return [{"id": c.id, "lesson": c.lesson, "section": c.section, "score": round(s, 2), "text": c.text}
            for c, s in _index.search(query, k)]


@server.tool()
async def ask_course(question: str) -> dict:
    """Answer a student question with the multi-agent assistant (planner, retriever, writer, reviewer)."""
    global _graph
    from .graph import ask, build_graph, make_llm

    if _graph is None:
        _graph = build_graph(make_llm(), _index)
    return await ask(_graph, question)


if __name__ == "__main__":
    server.run(transport=os.getenv("MCP_TRANSPORT", "stdio"))
