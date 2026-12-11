# Study Assistant Agents

A multi-agent assistant that answers student questions **only from the course material**, cites every
sentence, and says "I don't know" instead of guessing. Built with LangGraph, traced with LangSmith and
exposed as an MCP server so other tools (Claude Desktop, an IDE, another agent) can use it.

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
pytest -q                                             # 9 tests, no LLM needed (scripted model)

# with any OpenAI-compatible model (Ollama by default)
ollama pull qwen3:4b
python -m study_assistant "Why is accuracy misleading with imbalanced classes?"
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

`evals/questions.yaml` has 15 questions with the sections that hold each answer, plus one out-of-scope question
that must be refused.

```bash
python evals/run_eval.py             # retrieval: hit@1, hit@3, hit@5, MRR
python evals/run_eval.py --answers   # full graph: right section cited, abstains when it should
```

Current retrieval on this course: hit@1 = 1.0 and MRR = 1.0 over 14 answerable questions. The corpus is small,
so the answer-level evaluation (`--answers`) is the more informative number when changing models or prompts.

## Tests

- Retrieval: section chunking, top result for known questions, a quality floor on the eval set.
- Graph, with a scripted model: answer with citations, rewrite after a citation problem, abstain after two
  rejected drafts, abstain without calling the writer when the course has nothing relevant.
- MCP: starts the real server over stdio and calls `search_course`.
