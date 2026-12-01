"""Build a lexical index or retrieve course evidence without generating answers."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-lexical")
    build.add_argument("records", type=Path, help="Path to records.jsonl used to build Qdrant")
    build.add_argument("--collection", required=True)
    build.add_argument("--output", required=True, type=Path)
    search = commands.add_parser("search")
    search.add_argument("question")
    search.add_argument("--collection", required=True)
    search.add_argument("--lexical-index", required=True, type=Path)
    search.add_argument("--candidates", type=int, default=20)
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()
    if args.command == "build-lexical":
        from .hybrid import build_lexical_index
        count = build_lexical_index(args.records, args.output, args.collection)
        print(f"Indexed {count} approved records in {args.output}")
        return
    if args.candidates < 1 or args.top_k < 1:
        parser.error("--candidates and --top-k must be positive")
    from ..storage.qdrant_store import QdrantStore
    from .hybrid import retrieve_hybrid
    from .reranker import rerank
    results, timing = retrieve_hybrid(args.question, QdrantStore(args.collection), args.collection,
                                      args.lexical_index, args.candidates)
    if args.no_rerank:
        results = results[:args.top_k]
    else:
        results, timing["rerank_ms"] = rerank(args.question, results, args.top_k)
    print(json.dumps({"results": [item.to_dict() for item in results], "timing": timing}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
