"""Write a new records file with one manually corrected vision description."""
import argparse
import json
import os
import tempfile
from pathlib import Path


def approve(source, destination, record_id, corrected_text):
    source, destination = Path(source), Path(destination)
    if not corrected_text.strip():
        raise ValueError("Corrected description cannot be empty")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".vision-review-", dir=destination.parent)
    found = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as writer, source.open(encoding="utf-8") as reader:
            for line in reader:
                row = json.loads(line)
                if row.get("id") == record_id:
                    if row.get("method") != "vision":
                        raise ValueError("Selected record is not a vision description")
                    found += 1
                    row["text"] = "Visual description (human reviewed): " + corrected_text.strip()
                    row["review_status"] = "approved"
                writer.write(json.dumps(row, ensure_ascii=False) + "\n")
        if found != 1:
            raise ValueError(f"Expected exactly one matching vision record; found {found}")
        os.link(tmp, destination)
    finally:
        os.unlink(tmp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--id", required=True, help="Vision record ID from records.jsonl")
    parser.add_argument("--text", required=True, help="Description manually checked against the original")
    parser.add_argument("--output", type=Path, required=True, help="New records.jsonl path; must not exist")
    args = parser.parse_args()
    approve(args.records, args.output, args.id, args.text)
    print(f"Wrote reviewed records to {args.output}")


if __name__ == "__main__":
    main()
