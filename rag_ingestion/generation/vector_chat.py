"""Query the modular Qdrant RAG pipeline from the command line."""
import argparse
import json
from dataclasses import asdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--collection", required=True)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--lexical-index", help="Use a snapshot-matched SQLite index for hybrid retrieval")
    args = parser.parse_args()
    from ..pipelines.rag import RAGPipeline
    result = RAGPipeline(collection_name=args.collection, enable_reranking=not args.no_rerank,
                         lexical_index=args.lexical_index).answer(args.question)
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
