import json
import tempfile
import unittest
import types
from unittest.mock import patch
from pathlib import Path

from rag_ingestion.storage.index_course import index_snapshot, read_student_chunks


class IndexCourseTest(unittest.TestCase):
    def test_unverified_vision_descriptions_are_indexed(self):
        rows = [
            {"id": "a", "source": "s.pdf", "location": "page 1", "text": "uncertain graph", "audience": "student", "method": "vision", "review_status": "unverified"},
            {"id": "b", "source": "s.pdf", "location": "page 2", "text": "reviewed graph", "audience": "student", "method": "vision", "review_status": "approved"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows))
            self.assertEqual([chunk.content for chunk in read_student_chunks(path)], ["uncertain graph", "reviewed graph"])

    def test_new_snapshot_reuses_only_unchanged_embeddings(self):
        import numpy as np
        from qdrant_client import QdrantClient
        from rag_ingestion.storage.qdrant_store import QdrantStore
        client = QdrantClient(":memory:")
        encoded = []
        def embed(texts):
            encoded.extend(texts)
            return np.array([[1.0, float(i + 1)] for i in range(len(texts))], dtype=np.float32)
        embedding = types.ModuleType("rag_ingestion.embeddings.embedder")
        embedding.embedder_instance = types.SimpleNamespace(embed_batch=embed)
        def row(identifier, text):
            return {"id": identifier, "source": "x.pdf", "location": "page 1", "text": text, "audience": "student"}
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", {"rag_ingestion.embeddings.embedder": embedding}), \
                patch("rag_ingestion.storage.qdrant_store._get_client", return_value=client), \
                patch.object(QdrantStore, "_get_vector_size", return_value=2):
            path = Path(tmp) / "records.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in [row("a", "unchanged"), row("b", "old"), row("d", "deleted")]))
            index_snapshot(path, "old")
            encoded.clear()
            path.write_text("\n".join(json.dumps(r) for r in [row("a", "unchanged"), row("b", "changed"), row("c", "added")]))
            index_snapshot(path, "new", reuse_collection="old")
            self.assertEqual(encoded, ["changed", "added"])
            points, _ = client.scroll("new", limit=10, with_payload=True)
            self.assertEqual({p.payload["content"] for p in points}, {"unchanged", "changed", "added"})
            old, _ = client.scroll("old", limit=10, with_payload=True)
            self.assertIn("deleted", {p.payload["content"] for p in old})

    def test_index_batches_only_approved_records_and_rejects_existing_collection(self):
        calls = []
        client = types.SimpleNamespace(get_collections=lambda: types.SimpleNamespace(collections=[]))
        class Store:
            def __init__(self, name):
                calls.append(("collection", name))
            def upsert_chunks(self, batch, vectors):
                calls.append(([chunk.content for chunk in batch], vectors))
        storage = types.ModuleType("rag_ingestion.storage.qdrant_store")
        storage.QdrantStore = Store
        storage._get_client = lambda: client
        embedding = types.ModuleType("rag_ingestion.embeddings.embedder")
        embedding.embedder_instance = types.SimpleNamespace(embed_batch=lambda texts: [[1.0] for _ in texts])
        rows = [{"id": str(i), "source": "x.pdf", "location": "page 1", "text": str(i),
                 "audience": "restricted" if i == 2 else "student"} for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", {
                "rag_ingestion.storage.qdrant_store": storage, "rag_ingestion.embeddings.embedder": embedding}):
            path = Path(tmp) / "records.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows))
            self.assertEqual(index_snapshot(path, "new", 2), 3)
            self.assertEqual([call[0] for call in calls[1:]], [["0", "1"], ["3"]])
            client.get_collections = lambda: types.SimpleNamespace(collections=[types.SimpleNamespace(name="new")])
            with self.assertRaises(ValueError):
                index_snapshot(path, "new")

    def test_only_student_records_with_correct_locations(self):
        rows = [
            {"id": "a", "source": "lecture.pdf", "location": "page 4", "text": "search", "audience": "student"},
            {"id": "b", "source": "lab.ipynb", "location": "cell 3", "text": "output", "audience": "student", "method": "cell_output"},
            {"id": "c", "source": "exam.pdf", "location": "page 1", "text": "secret", "audience": "restricted"},
            {"id": "d", "source": "other.pdf", "location": "page 1", "text": "unknown"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows))
            chunks = list(read_student_chunks(path))
            self.assertEqual(len(chunks), 2)
            self.assertEqual([c.page for c in chunks], [3, 2])
            self.assertEqual(chunks[1].metadata["location"], "cell 3")
            self.assertEqual([c.chunk_id for c in chunks], [c.chunk_id for c in read_student_chunks(path)])
            self.assertNotIn("secret", [c.content for c in chunks])

    def test_invalid_student_record_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            path.write_text(json.dumps({"id": "a", "source": "a.pdf", "location": "page 0", "text": "x", "audience": "student"}))
            with self.assertRaises(ValueError):
                list(read_student_chunks(path))
