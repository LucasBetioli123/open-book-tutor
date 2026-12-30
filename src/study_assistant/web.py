"""Local page for the assistant: python -m study_assistant.web, then open http://localhost:8010"""
from __future__ import annotations

import asyncio
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .graph import ask, build_graph, make_llm
from .retrieval import CourseIndex, load_course

PAGE = Path(__file__).with_name("index.html")


def make_server(graph, port: int = 8010) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def reply_json(self, status: int, data: dict) -> None:
            self.reply(status, json.dumps(data, ensure_ascii=False).encode(), "application/json")

        def do_GET(self):
            if self.path == "/":
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            else:
                self.reply_json(404, {"error": "not found"})

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            try:
                question = json.loads(self.rfile.read(size))["question"].strip() if 0 < size < 10_000 else ""
            except (ValueError, KeyError, TypeError, AttributeError):
                question = ""
            if self.path != "/ask" or not question:
                return self.reply_json(400, {"error": "Write a question first."})
            try:
                self.reply_json(200, asyncio.run(ask(graph, question)))
            except Exception as exc:  # usually the model server is down
                self.reply_json(502, {"error": f"The model did not answer ({type(exc).__name__})."})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    server = make_server(build_graph(make_llm(), CourseIndex(load_course())))
    print("http://localhost:8010")
    server.serve_forever()


if __name__ == "__main__":
    main()
