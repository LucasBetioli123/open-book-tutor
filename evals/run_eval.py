"""Evaluation.

    python evals/run_eval.py              # retrieval only (no LLM): hit@k and MRR
    python evals/run_eval.py --answers    # full assistant: citation hit, abstention, rewrites

With LANGSMITH_TRACING=true every graph run (and every agent inside it) is traced in LangSmith."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from study_assistant.graph import ask, build_graph, make_llm  # noqa: E402
from study_assistant.retrieval import CourseIndex, load_course  # noqa: E402


def load_questions():
    return yaml.safe_load((ROOT / "questions.yaml").read_text(encoding="utf-8"))["questions"]


def retrieval_metrics(index: CourseIndex, questions, ks=(1, 3, 5)) -> dict:
    answerable = [q for q in questions if q["gold"]]
    hits = {k: 0 for k in ks}
    rr = 0.0
    for q in answerable:
        ranked = [c.id for c, _ in index.search(q["question"], max(ks))]
        first = next((i for i, cid in enumerate(ranked) if cid in q["gold"]), None)
        if first is not None:
            rr += 1 / (first + 1)
            for k in ks:
                hits[k] += first < k
    n = len(answerable)
    return {**{f"hit@{k}": round(hits[k] / n, 3) for k in ks}, "MRR": round(rr / n, 3), "n": n}


async def answer_metrics(questions) -> dict:
    graph = build_graph(make_llm(), CourseIndex(load_course()))
    rows = []
    for q in questions:
        out = await ask(graph, q["question"])
        if q["gold"]:
            ok = out["status"] == "answered" and bool(set(out["citations"] or []) & set(q["gold"]))
        else:
            ok = out["status"] == "abstained"
        rows.append({"id": q["id"], "question": q["question"], "ok": ok, **out})
        print(f"{q['id']}  ok={ok}  status={out['status']}  rewrites={out['rewrites']}")
    return {"accuracy": round(sum(r["ok"] for r in rows) / len(rows), 3), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true")
    args = parser.parse_args()
    questions = load_questions()
    report = {"retrieval": retrieval_metrics(CourseIndex(load_course()), questions)}
    print("retrieval:", report["retrieval"])
    if args.answers:
        report["answers"] = asyncio.run(answer_metrics(questions))
        print("answers accuracy:", report["answers"]["accuracy"])
    (ROOT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
