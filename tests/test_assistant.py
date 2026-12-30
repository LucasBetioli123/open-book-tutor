import importlib.util
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from study_assistant.graph import ABSTAIN, ask, build_graph, check_citations
from study_assistant.retrieval import CourseIndex, load_course
from study_assistant.scripted_llm import ScriptedChatModel
from study_assistant.web import make_server


@pytest.fixture(scope="module")
def index():
    return CourseIndex(load_course())


def model(*replies):
    return ScriptedChatModel(script=[AIMessage(content=r) for r in replies])


def test_course_is_chunked_by_section(index):
    ids = {c.id for c in index.chunks}
    assert "04-model-evaluation#data-leakage" in ids
    assert len(index.chunks) == 25


def test_search_finds_the_right_section(index):
    top = index.search("what is data leakage when scaling before the split", 1)[0][0]
    assert top.id == "04-model-evaluation#data-leakage"


def test_retrieval_eval_meets_floor(index):
    spec = importlib.util.spec_from_file_location("run_eval", Path(__file__).parents[1] / "evals" / "run_eval.py")
    run_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_eval)
    metrics = run_eval.retrieval_metrics(index, run_eval.load_questions())
    assert metrics["hit@3"] >= 0.85, metrics


def test_check_citations():
    assert check_citations("Leakage is bad [1]. It inflates scores [2].", 2) == ""
    assert "no citations" in check_citations("Leakage is bad and inflates scores.", 2)
    assert "do not exist" in check_citations("Leakage is bad and inflates scores [5].", 2)
    assert "without citation" in check_citations("Leakage is bad [1]. It also inflates every score.", 2)


@pytest.mark.asyncio
async def test_happy_path_answers_with_citations(index):
    llm = model('["data leakage", "scaling before split"]',
                "Leakage happens when test information reaches training [1]. Scaling before splitting is a classic example [1].",
                '{"supported": true, "problem": ""}')
    out = await ask(build_graph(llm, index), "What is data leakage?")
    assert out["status"] == "answered"
    assert out["citations"] == ["04-model-evaluation#data-leakage"]
    assert out["queries"] == ["data leakage", "scaling before split"]


@pytest.mark.asyncio
async def test_reviewer_forces_rewrite_then_accepts(index):
    llm = model('["overfitting"]',
                "Overfitting means the model memorizes noise. Use more data.",            # no citations
                "Overfitting means learning noise instead of the pattern [1].",
                '{"supported": true}')
    out = await ask(build_graph(llm, index), "What is overfitting?")
    assert out["status"] == "answered" and out["rewrites"] == 1


@pytest.mark.asyncio
async def test_judge_rejects_twice_then_abstains(index):
    llm = model('["overfitting"]',
                "Overfitting always happens with neural networks [1].",
                '{"supported": false, "problem": "not in source"}',
                "Overfitting only happens with deep models [1].",
                '{"supported": false, "problem": "not in source"}')
    out = await ask(build_graph(llm, index), "What is overfitting?")
    assert out["status"] == "abstained" and out["answer"] == ABSTAIN


@pytest.mark.asyncio
async def test_off_topic_question_abstains_without_writing(index):
    llm = model('["quantum chromodynamics gluon"]')  # only the planner is called
    out = await ask(build_graph(llm, index), "Explain quantum chromodynamics gluon confinement")
    assert out["status"] == "abstained" and llm.calls == 1


@pytest.mark.asyncio
async def test_mcp_search_tool():
    params = StdioServerParameters(command=sys.executable, args=["-m", "study_assistant.mcp_server"], env={**os.environ})
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            names = {t.name for t in (await session.list_tools()).tools}
            assert names == {"search_course", "ask_course"}
            res = await session.call_tool("search_course", {"query": "k-fold cross-validation", "k": 1})
            assert json.loads(res.content[0].text)["id"] == "05-overfitting-and-validation#k-fold-cross-validation"


def test_web_page_answers_with_sources(index):
    llm = model('["overfitting"]', "Overfitting is learning noise [1].", '{"supported": true, "problem": ""}')
    server = make_server(build_graph(llm, index), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"

    def post(body):
        return urllib.request.urlopen(urllib.request.Request(f"{url}/ask", data=body))

    try:
        assert b"Open Book" in urllib.request.urlopen(url).read()
        out = json.load(post(b'{"question": "What is overfitting?"}'))
        assert out["status"] == "answered" and out["sources"][0]["id"] == out["citations"][0]
        for bad in (b'{"question": " "}', b"not json", b"[]"):
            with pytest.raises(urllib.error.HTTPError, match="400"):
                post(bad)
        with pytest.raises(urllib.error.HTTPError, match="502"):  # the script is over: the model fails
            post(b'{"question": "And underfitting?"}')
    finally:
        server.shutdown()
