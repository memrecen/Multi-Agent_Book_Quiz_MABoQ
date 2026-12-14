import json
import re
from pathlib import Path

from llm import chat_json, render
from schemas import ChapterAnalysis, GlobalAnalysis


def split_chapters(text: str, max_words: int = 500) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur, n = [], [], 0
    for p in paras:
        w = len(p.split())
        if cur and n + w > max_words:
            chunks.append("\n\n".join(cur))
            cur, n = [], 0
        cur.append(p)
        n += w
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def analyze_book(book_path: str, title: str) -> dict:
    text = Path(book_path).read_text(encoding="utf-8")
    chapters = []
    for i, chunk in enumerate(split_chapters(text), 1):
        analysis = chat_json(render("analyzer_chapter", chapter_text=chunk),
                             schema=ChapterAnalysis)
        chapters.append({"id": i, "text": chunk, "analysis": analysis})
        print(f"Analyzed chunk {i}")

    analyses = json.dumps([c["analysis"] for c in chapters], ensure_ascii=False)
    global_info = chat_json(render("analyzer_global", chapter_analyses=analyses),
                            schema=GlobalAnalysis)
    return {"title": title, "chapters": chapters, "global": global_info}