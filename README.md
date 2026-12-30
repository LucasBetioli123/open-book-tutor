# Open Book Tutor

[![ci](https://github.com/LucasBetioli123/open-book-tutor/actions/workflows/ci.yml/badge.svg)](https://github.com/LucasBetioli123/open-book-tutor/actions/workflows/ci.yml)

**A tutor that only answers what the course says, and shows the page.** Four agents plan, search, write and review
each answer. Every sentence carries its source, and when the course doesn't cover the question, the tutor says so
instead of guessing.

**[Open the live demo](https://lucasbetioli123.github.io/open-book-tutor/)** and pick a question, nothing to install. It replays 15 answers recorded from the agents
running on a local model, including the one it got wrong.

[![Open Book Tutor: a question, the answer with numbered citations and the course sections it came from](docs/screen.png)](https://lucasbetioli123.github.io/open-book-tutor/)

Built with LangGraph, ready for LangSmith tracing and exposed as an MCP server, so other tools (Claude Desktop, an IDE,
another agent) can use it.

The course in `course/` is an introductory data science module (Python, pandas, descriptive statistics,
model evaluation, validation). Swap it for any set of Markdown lessons.

```mermaid
flowchart LR
    Q([question]) --> P[planner<br/>splits into queries]
    P --> R[retriever<br/>BM25 over sections]
    R -- no relevant source --> A[abstain]
    R --> W[writer<br/>answers with citations]
    W --> V{reviewer<br/>citations + LLM judge}
    V -- ok --> OUT([answer + cited sections])
    V -- problem, < 2 rewrites --> W
    V -- still failing --> A
```

## Why it is built this way

- **Separate roles, separate prompts.** The planner only plans, the writer only writes from the sources it receives,
  the reviewer only checks. Each step is small enough to test and to trace.
- **Cheap checks first.** The reviewer validates citations with code (every sentence cited, no invented source
  numbers) before spending an LLM call on the judge.
- **Abstention is a feature.** If retrieval finds nothing relevant, or the answer fails review twice, the student
  gets a clear "not in the course" message. For a learning product, a wrong confident answer is worse than none.

## Run

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                                             # 10 tests, no LLM needed (scripted model)

# with any OpenAI-compatible model (Ollama by default)
ollama pull qwen3:4b-instruct
python -m study_assistant.web                         # the screen above, on http://localhost:8010
python -m study_assistant "Why is accuracy misleading with imbalanced classes?"     # or in the terminal
```

Environment variables: `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `LLM_MODEL`. Set `LANGSMITH_TRACING=true` and
`LANGSMITH_API_KEY` to trace each run, with every agent as its own step.

### MCP

```bash
python -m study_assistant.mcp_server
```

Tools: `search_course(query, k)` and `ask_course(question)`. Example Claude Desktop config:

```json
{ "mcpServers": { "study-assistant": { "command": "python", "args": ["-m", "study_assistant.mcp_server"] } } }
```

## Evaluation

`evals/questions.yaml` has 15 questions: 14 with the sections that hold the answer, and one out of scope that must be
refused.

```bash
python evals/run_eval.py             # retrieval: hit@1, hit@3, hit@5, MRR
python evals/run_eval.py --answers   # full graph: right section cited, abstains when it should
```

Measured with `qwen3:4b-instruct`, a 4-billion-parameter model running on a laptop through Ollama:

| What was checked | Result |
|---|---|
| Right section among the results, first position (14 questions) | 14 of 14 |
| Full answer citing the right section, or refusing when it should (15 questions) | **14 of 15** |

The miss was a refusal: "Does correlation prove causation?" is in lesson 3, but the reviewer rejected both drafts and
the tutor gave up. It failed on the safe side: the 13 answers it did give hold up when read against the lessons.

## Tests

- Retrieval: section chunking, top result for known questions, a quality floor on the eval set.
- Graph, with a scripted model: answer with citations, rewrite after a citation problem, abstain after two
  rejected drafts, abstain without calling the writer when the course has nothing relevant.
- MCP: starts the real server over stdio and calls `search_course`.
