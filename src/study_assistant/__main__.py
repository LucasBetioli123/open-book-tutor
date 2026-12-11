"""python -m study_assistant "What is data leakage?" """
import asyncio
import json
import sys

from .graph import ask, build_graph, make_llm
from .retrieval import CourseIndex, load_course


def main() -> None:
    question = " ".join(sys.argv[1:]) or input("Question: ")
    graph = build_graph(make_llm(), CourseIndex(load_course()))
    print(json.dumps(asyncio.run(ask(graph, question)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
