import json
import base64
import tempfile
import unittest
import sys
import subprocess
from unittest.mock import patch
from pathlib import Path

import pymupdf

from rag_ingestion.preprocessing import course_corpus
from rag_ingestion.generation.course_chat import retrieve
from rag_ingestion.preprocessing.course_corpus import process, units, write_quality_report
from rag_ingestion.preprocessing.cleaning import clean_text, passages


class CourseCorpusTest(unittest.TestCase):
    def test_repeating_vision_description_is_indexed_as_unverified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "figure.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((40, 40), "A visual diagram is shown on this page with enough native text.")
                page.draw_line((50, 100), (180, 200))
                pdf.save(source)
            out = root / "current"
            out.mkdir()
            repeat = "The graph has no visible labels. " * 4
            with patch("rag_ingestion.preprocessing.course_corpus.describe_page", return_value=repeat):
                counts = process(source, out, True, None, vision="visual", vision_backend="llama")
            self.assertEqual(counts["vision"], 1)
            rows = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
            self.assertEqual(next(row for row in rows if row["method"] == "vision")["review_status"], "unverified")
            self.assertTrue(retrieve("visible labels", root))

    def test_missing_vision_description_is_flagged_not_indexed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "figure.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((40, 40), "A visual diagram is shown on this page with enough native text.")
                page.draw_line((50, 100), (180, 200))
                pdf.save(source)
            out = root / "current"
            out.mkdir()
            with patch("rag_ingestion.preprocessing.course_corpus.describe_page", return_value=""):
                counts = process(source, out, True, None, vision="visual", vision_backend="llama")
            self.assertEqual(counts["vision_missing"], 1)
            self.assertNotIn('"method": "vision"', (out / "records.jsonl").read_text())
            self.assertIn("vision model returned no description", (out / "review.jsonl").read_text())

    def test_notebook_output_vision_description_is_indexed_without_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.draw_line((30, 30), (100, 100))
                image = page.get_pixmap().tobytes("png")
            source = root / "plot.ipynb"
            source.write_text(json.dumps({"cells": [{"cell_type": "code", "source": "plot()", "outputs": [
                {"output_type": "display_data", "data": {"image/png": base64.b64encode(image).decode()}}]}]}))
            out = root / "current"
            out.mkdir()
            with patch("rag_ingestion.preprocessing.course_corpus.describe_image", return_value="A blue line rises."):
                process(source, out, True, None, vision="visual", vision_backend="llama")
            rows = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
            vision = next(row for row in rows if row["method"] == "vision")
            self.assertEqual(vision["location"], "cell 1")
            self.assertTrue((out / vision["preview"]).is_file())
            self.assertTrue(retrieve("blue line", root))
            self.assertEqual(vision["review_status"], "unverified")
            self.assertNotIn("verify model-generated", (out / "review.jsonl").read_text())

    def test_full_build_exports_candidates_without_synthetic_examples(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            def prepare(_source, run, *_args):
                rows = [
                    {"source": "Tutorials/Tuto1.pdf", "location": "page 1", "text": "Exercise 1\nQuestion"},
                    {"source": "Tutorials/solutions/Tuto1.pdf", "location": "page 1", "text": "Exercise 1\nSolution"},
                ]
                (run / "records.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
                (run / "review.jsonl").write_text("")
                (run / "changes.json").write_text('{"deleted": []}')
                return {"files": 2}
            with patch.object(sys, "argv", ["course_corpus", "--output", str(output)]), \
                    patch.object(course_corpus, "process", side_effect=prepare):
                course_corpus.main()
            current = output / "current"
            self.assertTrue((current / "annotation_candidates.jsonl").is_file())
            self.assertIn("tutorial-1-exercise-1", (current / "annotation_candidates.jsonl").read_text())
            self.assertEqual(list(current.glob("sft_*.jsonl")), [])

    def test_failed_build_keeps_current_and_reports_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.md"
            source.write_text("valid initial content")
            output = root / "output"
            cmd = [sys.executable, "-m", "rag_ingestion.preprocessing.course_corpus", str(source), "--output", str(output)]
            subprocess.run(cmd, check=True, capture_output=True)
            old = (output / "current").resolve()
            broken = root / "broken.pdf"
            broken.write_bytes(b"not a pdf")
            failed = subprocess.run([sys.executable, "-m", "rag_ingestion.preprocessing.course_corpus", str(broken), "--output", str(output)], capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual((output / "current").resolve(), old)
            report = json.loads((output / "last-failure.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("broken.pdf", report["error"])

    def test_scanned_math_is_flagged_with_page_preview(self):
        tessdata = Path(sys.prefix) / "share/tessdata"
        if not (tessdata / "eng.traineddata").is_file():
            self.skipTest("English OCR data not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "scan.pdf"
            with pymupdf.open() as native:
                p = native.new_page()
                p.insert_text((72, 80), "f(n) = g(n) + h(n)", fontsize=20)
                image = p.get_pixmap(dpi=200).tobytes("png")
                with pymupdf.open() as pdf:
                    pdf.new_page().insert_image(p.rect, stream=image)
                    pdf.save(source)
            out = root / "current"
            out.mkdir()
            process(source, out, True, str(tessdata))
            reviews = [json.loads(line) for line in (out / "review.jsonl").read_text().splitlines()]
            self.assertTrue(any(row["method"] == "ocr" for row in reviews))
            self.assertTrue(any(row.get("preview") and (out / row["preview"]).is_file() for row in reviews))

    def test_incremental_extract_reuses_unchanged_and_drops_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw" / "Lectures"
            raw.mkdir(parents=True)
            (raw / "keep.md").write_text("unchanged source")
            (raw / "change.md").write_text("old content")
            (raw / "delete.md").write_text("deleted content")
            first, second = root / "first", root / "second"
            first.mkdir()
            second.mkdir()
            process(raw.parent, first, False, None)
            (raw / "change.md").write_text("new content")
            (raw / "delete.md").unlink()
            (raw / "add.md").write_text("new document")
            with patch("rag_ingestion.preprocessing.course_corpus.units", wraps=units) as extractor:
                counts = process(raw.parent, second, False, None, previous=first)
            self.assertEqual(extractor.call_count, 2)
            self.assertEqual((counts["files_reused"], counts["files_extracted"], counts["files_deleted"]), (1, 2, 1))
            self.assertEqual(json.loads((second / "changes.json").read_text())["deleted"], ["Lectures/delete.md"])
            self.assertNotIn("deleted content", (second / "records.jsonl").read_text())
            write_quality_report(second, counts)
            self.assertEqual(json.loads((second / "quality_report.json").read_text())["status"], "complete")

    def test_math_preserves_superscript_and_paragraphs(self):
        text = clean_text("x² + y² = z²\n\nSecond paragraph.")
        self.assertIn("x²", text)
        self.assertEqual(list(passages(text)), [text])

    def test_repeated_margin_removed_without_dropping_main_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "lecture.pdf"
            with pymupdf.open() as pdf:
                for number in range(1, 4):
                    page = pdf.new_page()
                    page.insert_text((50, 25), "AI101 Course Header")
                    page.insert_text((50, 300), f"Important unique lesson material {number}")
                    page.insert_text((300, 820), str(number))
                pdf.save(source)
            out = root / "out"
            out.mkdir()
            process(source, out, True, None)
            content = (out / "records.jsonl").read_text()
            self.assertNotIn("AI101 Course Header", content)
            self.assertIn("Important unique lesson material", content)

    def test_rebuilding_after_a_document_change_preserves_prior_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "lesson.md"
            source.write_text("original lesson material", encoding="utf-8")
            first, second = root / "first", root / "second"
            first.mkdir()
            second.mkdir()
            process(source, first, True, None)
            source.write_text("updated lesson material", encoding="utf-8")
            process(source, second, True, None)
            self.assertIn("original lesson", (first / "records.jsonl").read_text())
            self.assertIn("updated lesson", (second / "records.jsonl").read_text())
            self.assertNotEqual(json.loads((first / "manifest.jsonl").read_text())["sha256"],
                                json.loads((second / "manifest.jsonl").read_text())["sha256"])

    def test_pdf_table_is_extracted_and_reviewed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "table.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                for y in (80, 110, 140):
                    page.draw_line((50, y), (350, y))
                for x in (50, 200, 350):
                    page.draw_line((x, 80), (x, 140))
                for x, y, text in ((60, 100, "Algorithm"), (210, 100, "Frontier"),
                                   (60, 130, "BFS"), (210, 130, "FIFO queue")):
                    page.insert_text((x, y), text)
                pdf.save(source)
            out = root / "current"
            out.mkdir()
            counts = process(source, out, True, None, extract_tables=True)
            self.assertGreaterEqual(counts["tables"], 1)
            records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
            table = next(row for row in records if row["content_type"] == "table")
            self.assertIn("| BFS | FIFO queue |", table["text"])
            self.assertEqual(table["location"], "page 1")
            self.assertEqual(len(table["bbox"]), 4)
            self.assertTrue(any(hit[0] == table["text"] for hit in retrieve("FIFO queue", root)))
            self.assertIn("verify detected table", (out / "review.jsonl").read_text())

    def test_extract_visual_assets_from_pdf_and_notebook(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            for folder in ("Lectures", "Labs"):
                (raw / folder).mkdir(parents=True)
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((40, 40), "A page with a vector graph and enough visible text to avoid OCR.")
                page.draw_line((50, 100), (180, 200))
                image = page.get_pixmap().tobytes("png")
                pdf.save(raw / "Lectures" / "graph.pdf")
            notebook = {"cells": [{"cell_type": "code", "source": "plot()", "outputs": [
                {"output_type": "display_data", "data": {"image/png": base64.b64encode(image).decode(), "text/plain": "plot"}}]}]}
            (raw / "Labs" / "plot.ipynb").write_text(json.dumps(notebook))
            out = root / "current"
            out.mkdir()
            counts = process(raw, out, False, None, extract_visuals="detected")
            self.assertEqual(counts["visual_assets"], 2)
            assets = [json.loads(line) for line in (out / "visual_assets.jsonl").read_text().splitlines()]
            self.assertEqual({asset["kind"] for asset in assets}, {"pdf_page", "notebook_output"})
            self.assertEqual({asset["audience"] for asset in assets}, {"student", "restricted"})
            for asset in assets:
                self.assertTrue((out / asset["path"]).is_file())
            self.assertEqual((out / next(a["path"] for a in assets if a["kind"] == "notebook_output")).read_bytes(), image)

    def test_visual_positions_and_vision_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "graph.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((40, 40), "Figure one shows the state transitions in this graph.")
                pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
                pix.clear_with(255)
                page.insert_image(pymupdf.Rect(100, 100, 300, 300), stream=pix.tobytes("png"))
                pdf.save(source)
            out = root / "output"
            out.mkdir()
            with patch("rag_ingestion.preprocessing.course_corpus.describe_image", return_value="A graph") as describe:
                process(source, out, True, None, vision="all", extract_visuals="all")
            self.assertEqual(describe.call_count, 2)  # image crop and whole page
            assets = [json.loads(line) for line in (out / "visual_assets.jsonl").read_text().splitlines()]
            crop = next(item for item in assets if item["kind"] == "pdf_image_crop")
            self.assertEqual(crop["bbox"], [100.0, 100.0, 300.0, 300.0])
            self.assertIn("state transitions", crop["nearby_text"])
            self.assertTrue(crop["related_text_ids"])
            records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
            description = next(item for item in records if item["method"] == "vision")
            self.assertEqual(set(description["visual_asset_ids"]), {item["id"] for item in assets})
            self.assertTrue(set(crop["related_text_ids"]).issubset({item["id"] for item in records}))

    def test_notebook_outputs_are_linked_chunked_and_access_controlled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            cell = {"cell_type": "code", "source": ["print('result')"], "outputs": [
                {"output_type": "stream", "text": ["unique_stream\n", "x" * 4100]},
                {"output_type": "execute_result", "data": {"text/plain": "unique_result", "image/png": "SECRET_IMAGE"}},
                {"output_type": "display_data", "data": {"text/plain": ["unique_display"]}},
                {"output_type": "error", "ename": "ValueError", "evalue": "unique_error"}]}
            for folder in ("Lectures", "Labs"):
                (raw / folder).mkdir(parents=True)
                (raw / folder / "lab.ipynb").write_text(json.dumps({"cells": [cell]}))
            out = root / "current"
            out.mkdir()
            process(raw, out, False, None)
            records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
            outputs = [row for row in records if row["method"] == "cell_output"]
            self.assertEqual(len(outputs), 4)
            self.assertTrue(all(row["content_type"] == "notebook_output" for row in outputs))
            self.assertTrue(any(row["content_type"] == "code" for row in records))
            self.assertTrue(all(row["location"] == row["parent_location"] == "cell 1" for row in outputs))
            self.assertTrue(all(len(row["text"]) <= 4050 for row in outputs))
            self.assertEqual(len({row["id"] for row in records}), len(records))
            self.assertNotIn("SECRET_IMAGE", json.dumps(records))
            hits = retrieve("unique_stream", root)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0][1], "Lectures/lab.ipynb")
            self.assertIn("unique_error", json.dumps(outputs))
            self.assertNotIn("unique_stream", (out / "lm_train.jsonl").read_text())

    def test_vision_records_are_searchable_only_for_student_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            for folder in ("Lectures", "Exams"):
                (raw / folder).mkdir(parents=True)
                with pymupdf.open() as pdf:
                    pdf.new_page().insert_text((75, 75), "Question about a diagram.")
                    pdf.save(raw / folder / "diagram.pdf")
            out = root / "current"
            out.mkdir()
            with patch("rag_ingestion.preprocessing.course_corpus.describe_page", return_value="Node alpha connects to node beta."):
                counts = process(raw, out, False, None, vision="all")
            self.assertEqual(counts["vision"], 2)
            hits = retrieve("alpha beta", root)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0][1], "Lectures/diagram.pdf")
            records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
            captions = [row for row in records if row["method"] == "vision"]
            self.assertEqual(len(captions), 2)
            self.assertTrue(all(row["preview"] and (out / row["preview"]).exists() for row in captions))
            self.assertNotIn("alpha", (out / "lm_train.jsonl").read_text())

    def test_local_index_and_notebook(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            (raw / "Lectures").mkdir(parents=True)
            (raw / "Exams").mkdir()
            (raw / "Labs").mkdir()
            for folder, text in (("Lectures", "A FIFO frontier implements breadth first search."),
                                 ("Exams", "Hidden grading solution about a FIFO frontier.")):
                with pymupdf.open() as pdf:
                    pdf.new_page().insert_text((75, 75), text)
                    pdf.save(raw / folder / "identical.pdf")
            code = "def next_node(queue):\n    return queue.popleft()"
            (raw / "Labs/lab.ipynb").write_text(json.dumps({"cells": [{"cell_type": "code", "source": code}]}))
            out = root / "current"
            out.mkdir()
            counts = process(raw, out, False, None)
            self.assertEqual(counts["files"], 3)
            self.assertEqual(retrieve("FIFO frontier?", root),
                             [("A FIFO frontier implements breadth first search.", "Lectures/identical.pdf", "page 1")])
            records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
            self.assertIn(code, [r["text"] for r in records])
            self.assertEqual(len({r["id"] for r in records}), 3)
