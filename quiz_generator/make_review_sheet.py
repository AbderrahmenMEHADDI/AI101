"""Turn generated quiz JSON files into a CSV that a human reviewer fills in.

Run from the repo root:
    python -m quiz_generator.make_review_sheet quiz1.json quiz2.json \
        -o data/annotated/qa_pairs/quiz_review.csv
"""

import argparse
import csv
import json
from pathlib import Path

COLUMNS = [
    "quiz_id", "question_id", "type", "chapter", "topic", "difficulty",
    "question", "options", "answer", "explanation", "sources",
    # filled in by the reviewer
    "correctness_1_5", "clarity_1_5", "distractors_1_5",
    "difficulty_agrees_yes_no", "single_correct_yes_no", "accept_yes_no", "comments",
]


def build_rows(quiz_files):
    rows = []
    for path in quiz_files:
        quiz = json.loads(Path(path).read_text(encoding="utf-8"))
        for q in quiz["questions"]:
            rows.append({
                "quiz_id": quiz["quiz_id"],
                **{k: q[k] for k in ("question_id", "type", "chapter", "topic",
                                     "difficulty", "question", "answer", "explanation")},
                "options": " | ".join(q["options"]),
                "sources": "; ".join(f"{s['doc_id']} ({s['location']})" for s in q["sources"]),
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("quiz_files", nargs="+")
    parser.add_argument("-o", "--output", default="data/annotated/qa_pairs/quiz_review.csv")
    args = parser.parse_args()

    rows = build_rows(args.quiz_files)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: opens cleanly in Excel
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} questions to {out}")


if __name__ == "__main__":
    main()