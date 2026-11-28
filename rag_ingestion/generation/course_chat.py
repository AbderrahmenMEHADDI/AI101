"""Query the prepared student index with a local OpenAI-compatible llama-server."""
import argparse
import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.request import Request, urlopen

from ..preprocessing.course_corpus import OUTPUT

STOP = set("a an the is are am was were do does did how what which who why of for to in on and or with me you i it its from as by at this that explain please my can could would should".split())


def retrieve(question, directory):
    query = re.sub(r"\ba\s*[*∗]", "astar heuristic evaluation", question.casefold())
    terms = list(dict.fromkeys(t for t in re.findall(r"\w+", query) if t not in STOP))
    expansions = {"bfs": '"breadth first"', "dfs": '"depth first"', "csp": '"constraint satisfaction"'}
    if not terms:
        return []
    expression = " OR ".join(f'"{term}"' for term in terms[:40])
    for term in terms[:40]:
        if term in expansions:
            expression += " OR " + expansions[term]
    database = (Path(directory) / "current/course.sqlite").resolve()
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute("SELECT text, source, location FROM passages WHERE passages MATCH ? ORDER BY rank LIMIT 4",
                          (expression,)).fetchall()


def answer(question, directory=None):
    hits = retrieve(question, directory or os.getenv("COURSE_CORPUS", OUTPUT))
    if not hits:
        return {"response": "I could not find a matching course passage.", "sources": []}
    sources = [f"{source}, {location}" for _, source, location in hits]
    context = "\n\n".join(f"[{i}] {text[:1600]}" for i, (text, _, _) in enumerate(hits, 1))
    payload = {"model": os.getenv("COURSE_MODEL", "local"), "temperature": 0,
               "max_tokens": 220, "messages": [
                   {"role": "system", "content": "Tutor an introductory AI student. Use the supplied excerpts as evidence. Give a concise answer. If they do not answer the question, say so."},
                   {"role": "user", "content": f"Course excerpts:\n{context}\n\nStudent question: {question}"}]}
    url = os.getenv("COURSE_CHAT_URL", "http://127.0.0.1:18081/v1/chat/completions")
    req = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=90) as response:
        message = json.load(response)["choices"][0]["message"]["content"]
    return {"response": message.strip(), "sources": sources}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(json.dumps(answer(args.question, args.output), ensure_ascii=False, indent=2))
