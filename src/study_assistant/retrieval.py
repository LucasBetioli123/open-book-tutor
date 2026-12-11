"""Course material: loading, chunking by section and BM25 search."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

DEFAULT_COURSE_DIR = Path(__file__).resolve().parents[2] / "course"

STOPWORDS = set("""a an and are as at be by can do does for from how i if in is it its of on or so that the
their them then there these this to was what when which who why with you your""".split())


@dataclass(frozen=True)
class Chunk:
    id: str          # e.g. "04-model-evaluation#data-leakage"
    lesson: str      # "Lesson 4 - Evaluating a model"
    section: str     # "Data leakage"
    text: str


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return [t for t in re.findall(r"[a-z0-9]+", text) if t not in STOPWORDS and len(t) > 1]


def load_course(course_dir: Path = DEFAULT_COURSE_DIR) -> list[Chunk]:
    """One chunk per '## ' section, prefixed with the lesson title so it stands on its own."""
    chunks = []
    for path in sorted(course_dir.glob("*.md")):
        lesson, section, lines = path.stem, None, []
        lesson_title = path.stem

        def flush():
            if section and lines:
                body = " ".join(l.strip() for l in lines if l.strip())
                chunks.append(Chunk(f"{path.stem}#{slug(section)}", lesson_title, section, body))

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                lesson_title = line[2:].strip()
            elif line.startswith("## "):
                flush()
                section, lines = line[3:].strip(), []
            else:
                lines.append(line)
        flush()
    return chunks


class CourseIndex:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(f"{c.section} {c.section} {c.text}") for c in chunks])

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.chunks, scores), key=lambda x: x[1], reverse=True)
        return [(c, float(s)) for c, s in ranked[:k] if s > 0]
