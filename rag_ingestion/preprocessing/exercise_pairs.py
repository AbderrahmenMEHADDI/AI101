"""Locate possible question/solution matches for human annotation."""
import json
import re
from collections import defaultdict


def exercise_blocks(records):
    blocks = {}
    current = None
    for record in records:
        for line in record["text"].splitlines():
            heading = re.match(r"^\s*Exercise\s+(\d+)\b", line, re.I)
            if heading:
                current = int(heading[1])
            if current is None:
                continue
            block = blocks.setdefault(current, {"locations": [], "lines": []})
            if record["location"] not in block["locations"]:
                block["locations"].append(record["location"])
            block["lines"].append(line)
    return {number: {"locations": block["locations"], "text": "\n".join(block["lines"]).strip()}
            for number, block in blocks.items()}


def export_candidates(out):
    docs = defaultdict(list)
    with (out / "records.jsonl").open() as records:
        for line in records:
            row = json.loads(line)
            if row["source"].startswith("Tutorials/"):
                docs[row["source"]].append(row)
    count = 0
    with (out / "annotation_candidates.jsonl").open("w") as stream:
        for key, records in docs.items():
            match = re.match(r"Tutorials/solutions/Tuto\s*(\d+)", key, re.I)
            if not match:
                continue
            worksheet = f"Tutorials/Tuto{match[1]}.pdf"
            questions = exercise_blocks(docs.get(worksheet, []))
            for number, solution in exercise_blocks(records).items():
                if number not in questions:
                    continue
                row = {"family": f"tutorial-{match[1]}-exercise-{number}",
                       "question_source": worksheet, "solution_source": key,
                       "question_candidate": questions[number], "solution_candidate": solution,
                       "status": "needs_instructor_review"}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    return count
