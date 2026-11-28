import io
import json
import unittest
from unittest.mock import patch
import pymupdf
import tempfile
from pathlib import Path

from rag_ingestion.extractors.vision import describe_image, has_repetition
from rag_ingestion.preprocessing.course_corpus import describe_page
from rag_ingestion.preprocessing.review_vision import approve
from rag_ingestion.storage.index_course import read_student_chunks


class VisionTest(unittest.TestCase):
    def test_human_review_creates_new_searchable_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, reviewed = root / "original.jsonl", root / "reviewed.jsonl"
            row = {"id": "v1", "source": "lecture.pdf", "location": "page 1", "audience": "student",
                   "method": "vision", "review_status": "unverified", "text": "incorrect edge"}
            source.write_text(json.dumps(row) + "\n")
            self.assertEqual(list(read_student_chunks(source)), [])
            approve(source, reviewed, "v1", "Arad connects to Sibiu with weight 140.")
            self.assertEqual(json.loads(source.read_text())["review_status"], "unverified")
            chunks = list(read_student_chunks(reviewed))
            self.assertEqual(len(chunks), 1)
            self.assertIn("Arad connects to Sibiu", chunks[0].content)
            with self.assertRaises(FileExistsError):
                approve(source, reviewed, "v1", "anything")

    def test_repeated_vision_sentences_are_detected(self):
        sentence = "The graph is not labeled with names."
        self.assertTrue(has_repetition(" ".join([sentence] * 3)))
        self.assertFalse(has_repetition("A graph with two nodes. An edge joins them."))

    def test_pdf_vision_uses_embedded_image_crop(self):
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
            pix.clear_with(255)
            page.insert_image(pymupdf.Rect(100, 100, 300, 300), stream=pix.tobytes("png"))
            with patch("rag_ingestion.preprocessing.course_corpus.describe_image", return_value="A graph") as describe:
                self.assertIn("A graph", describe_page(page, "local", "http://localhost", "llama"))
            cropped = pymupdf.Pixmap(describe.call_args.args[0])
            self.assertLess(cropped.width, page.rect.width * 150 / 72)

    def test_llama_receives_image_and_returns_description(self):
        response = io.BytesIO(json.dumps({"choices": [{"message": {"content": "A connects to B."}}]}).encode())
        with patch("rag_ingestion.extractors.vision.urlopen", return_value=response) as send:
            self.assertEqual(describe_image(b"png", "image/png", "local", "http://127.0.0.1:18082", "llama"), "A connects to B.")
        request = send.call_args.args[0]
        self.assertTrue(request.full_url.endswith("/v1/chat/completions"))
        parts = json.loads(request.data)["messages"][0]["content"]
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_ollama_no_visual(self):
        response = io.BytesIO(b'{"message":{"content":"NO_VISUAL"}}')
        with patch("rag_ingestion.extractors.vision.urlopen", return_value=response):
            self.assertEqual(describe_image(b"png", "image/png", "model", "http://127.0.0.1:11434"), "")
