"""Index a prepared course snapshot in a new Qdrant collection.

Only records explicitly marked student are eligible. This command never deletes
or replaces an existing collection; use a new name for each snapshot.
"""
import argparse
import json
import re
import uuid
from pathlib import Path

from ..core.schema import Chunk


def read_student_chunks(records_path):
    """Convert explicitly approved records into the shared RAG chunk schema."""
    with Path(records_path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if row.get("audience") != "student":
                continue
            if row.get("method") == "vision" and row.get("review_status") != "approved":
                continue
            location = row.get("location", "")
            match = re.fullmatch(r"(page|cell|document) (\d+)", location)
            if not match or int(match.group(2)) < 1:
                raise ValueError(f"Invalid location in record {number}: {location!r}")
            if not all(isinstance(row.get(key), str) and row[key].strip() for key in ("id", "source", "text")):
                raise ValueError(f"Missing id, source or text in record {number}")
            chunk_type = "table" if row.get("content_type") == "table" else "text"
            yield Chunk(
                chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, "ai101-course:" + row["id"])),
                doc_id=row["source"], chunk_type=chunk_type, content=row["text"],
                page=int(match.group(2)) - 1, atomic=chunk_type == "table",
                metadata={"location": location, "method": row.get("method"),
                          "content_type": row.get("content_type"),
                          "bbox": row.get("bbox"),
                          "parent_record_id": row.get("parent_record_id"),
                          "audience": "student", "record_id": row["id"]},
            )


def index_snapshot(records_path, collection, batch_size=32, reuse_collection=None):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    # Validate the input and avoid creating an empty collection.
    from ..retrieval.hybrid import file_digest
    snapshot_hash = file_digest(records_path)
    count = sum(1 for _ in read_student_chunks(records_path))
    if file_digest(records_path) != snapshot_hash:
        raise ValueError("Records changed while validating; retry with an unchanged snapshot")
    if not count:
        raise ValueError("No student-approved records found")
    from .qdrant_store import QdrantStore, _get_client
    from ..embeddings.embedder import embedder_instance
    from ..core import config
    import numpy as np

    client = _get_client()
    existing = {c.name for c in client.get_collections().collections}
    if collection in existing:
        raise ValueError("Collection already exists; choose a new name to avoid stale or mixed records")
    if reuse_collection and reuse_collection not in existing:
        raise ValueError("Reuse collection does not exist")
    old_store = QdrantStore(reuse_collection) if reuse_collection else None
    store = QdrantStore(collection)

    def write_batch(items):
        old = {}
        if old_store:
            points = old_store.client.retrieve(collection_name=reuse_collection,
                ids=[item.chunk_id for item in items], with_payload=True, with_vectors=True)
            old = {str(point.id): point for point in points}
        vectors = [None] * len(items)
        pending, indices = [], []
        for index, item in enumerate(items):
            point = old.get(item.chunk_id)
            payload = point.payload if point and point.payload else {}
            metadata = payload.get("metadata") or {}
            if (point and metadata.get("embedding_model") == config.EMBEDDING_MODEL and
                    metadata.get("audience") == "student" and payload.get("content") == item.content):
                vector = point.vector
                if isinstance(vector, dict):
                    vector = vector.get(old_store._vector_name)
                if vector is not None and len(vector) == store._get_vector_size():
                    vectors[index] = vector
                    continue
            pending.append(item.content)
            indices.append(index)
        if pending:
            for index, vector in zip(indices, embedder_instance.embed_batch(pending)):
                vectors[index] = vector
        store.upsert_chunks(items, np.asarray(vectors, dtype=np.float32))

    batch = []
    for chunk in read_student_chunks(records_path):
        chunk.metadata["snapshot_sha256"] = snapshot_hash
        chunk.metadata["embedding_model"] = config.EMBEDDING_MODEL
        batch.append(chunk)
        if len(batch) == batch_size:
            write_batch(batch)
            batch = []
    if batch:
        write_batch(batch)
    if file_digest(records_path) != snapshot_hash:
        raise ValueError("Records changed during indexing; collection may be incomplete")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Snapshot directory, or parent containing current/")
    parser.add_argument("--collection", required=True, help="New Qdrant collection name")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--reuse-collection", help="Reuse matching embeddings from an existing compatible collection")
    parser.add_argument("--dry-run", action="store_true", help="Validate and count eligible records without Qdrant")
    args = parser.parse_args()
    path = args.snapshot
    records = path / "records.jsonl" if (path / "records.jsonl").is_file() else path / "current" / "records.jsonl"
    if args.dry_run:
        count = sum(1 for _ in read_student_chunks(records))
        print(f"{count} student-approved records ready for collection {args.collection}")
    else:
        print(f"Indexed {index_snapshot(records, args.collection, args.batch_size, args.reuse_collection)} records into {args.collection}")


if __name__ == "__main__":
    main()
