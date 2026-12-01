import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from types import ModuleType
from unittest.mock import patch

from rag_ingestion.retrieval.hybrid import build_lexical_index, lexical_search, reciprocal_rank_fusion, retrieve_hybrid, file_digest


class HybridRetrievalTest(unittest.TestCase):
    def test_lexical_query_filters_stopwords_and_expands_course_shortcuts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = root / "records.jsonl"
            passages = {
                "noise": "What is the purpose of this chapter?",
                "astar": "Astar uses an admissible heuristic",
                "bfs": "Breadth first search uses a queue",
                "dfs": "Depth first search uses a stack",
                "csp": "Constraint satisfaction problems involve variables",
            }
            rows = [dict(id=name, source=f"{name}.pdf", location="page 1", audience="student", text=content)
                    for name, content in passages.items()]
            records.write_text("\n".join(json.dumps(row) for row in rows))
            index = root / "lexical.sqlite"
            build_lexical_index(records, index, "test")

            self.assertEqual(lexical_search("What is the?", index, "test"), [])
            for shortcut, source in {"A*": "astar", "A∗": "astar", "BFS": "bfs", "DFS": "dfs", "CSP": "csp"}.items():
                with self.subTest(shortcut=shortcut):
                    hits = lexical_search(f"What is the {shortcut}?", index, "test")
                    self.assertEqual([hit["doc_id"] for hit in hits], [f"{source}.pdf"])

    def test_hybrid_retrieves_same_snapshot_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = root / "records.jsonl"
            rows = [{"id": "a", "source": "lab.pdf", "location": "page 1", "text": "BFS frontier", "audience": "student"}]
            records.write_text("\n".join(json.dumps(row) for row in rows))
            index = root / "index.sqlite"
            build_lexical_index(records, index, "test")
            payload = lexical_search("BFS", index, "test")[0]
            class Result:
                def __init__(self, data, vector_score):
                    self.chunk_id = data["chunk_id"]
                    self.metadata = data.get("metadata", {})
            dense_payload = dict(payload, metadata={"audience": "student", "snapshot_sha256": file_digest(records)})
            dense = Result(dense_payload, 0.9)
            fake = ModuleType("rag_ingestion.retrieval.retriever")
            fake.RetrievalResult = Result
            fake.retrieve = lambda *args, **kwargs: ([dense], {})
            with patch.dict("sys.modules", {"rag_ingestion.retrieval.retriever": fake}):
                results, timings = retrieve_hybrid("BFS", object(), "test", index, 10)
                self.assertEqual(len(results), 1)
                self.assertEqual(timings["lexical_candidates"], 1)
                dense.metadata["snapshot_sha256"] = "wrong"
                with self.assertRaises(ValueError):
                    retrieve_hybrid("BFS", object(), "test", index, 10)

    def test_snapshot_and_audience_restrictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = root / "records.jsonl"
            rows = [
                {"id": "a", "source": "lab.ipynb", "location": "cell 3", "text": "BFS uses a FIFO queue", "audience": "student"},
                {"id": "b", "source": "exam.pdf", "location": "page 2", "text": "BFS private solution", "audience": "restricted"},
                {"id": "c", "source": "lecture.pdf", "location": "page 4", "text": "BFS FIFO table", "audience": "student", "content_type": "table"},
            ]
            records.write_text("\n".join(json.dumps(row) for row in rows))
            index = root / "lexical.sqlite"
            self.assertEqual(build_lexical_index(records, index, "test"), 2)
            results = lexical_search("BFS", index, "test", records=records)
            self.assertEqual(len(results), 2)
            self.assertIn("cell 3", [row["metadata"]["location"] for row in results])
            tables = lexical_search("BFS", index, "test", chunk_type_filter="table")
            self.assertEqual(len(tables), 1)
            self.assertEqual(tables[0]["doc_id"], "lecture.pdf")
            self.assertEqual(lexical_search("BFS", index, "test", doc_id_filter="exam.pdf"), [])
            with self.assertRaises(ValueError):
                lexical_search("BFS", index, "wrong")
            records.write_text(records.read_text() + "\n")
            with self.assertRaises(ValueError):
                lexical_search("BFS", index, "test", records=records)
            with self.assertRaises(FileExistsError):
                build_lexical_index(records, index, "test")

    def test_rank_fusion_prefers_agreement_and_deduplicates(self):
        one = SimpleNamespace(chunk_id="one")
        two = SimpleNamespace(chunk_id="two")
        three = SimpleNamespace(chunk_id="three")
        result = reciprocal_rank_fusion([[one, two], [three, two, two]], 3)
        self.assertEqual(result[0].chunk_id, "two")
        self.assertEqual(len(result), 3)
        self.assertGreater(two.fusion_score, one.fusion_score)
