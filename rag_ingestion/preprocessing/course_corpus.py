"""Prepare course documents locally. Run python -m rag_ingestion.preprocessing.course_corpus --help."""
import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path
from ..loaders.notebook_loader import cells as notebook_cells, text_value as notebook_text, text_outputs as notebook_outputs
from ..extractors.visual_assets import extract_visual_assets, visual_id
from ..classifiers.record_classifier import classify_record
from ..extractors.prepared_tables import tables_on_page
from ..extractors.vision import describe_image
from .cleaning import clean_text, has_equation, suspicious_text, passages as structured_passages, repeated_page_margins, clean_page_margins
from .cache import cache_key, restore, save


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/preprocessing/outputs"
DEFAULT_POLICY = ROOT / "configs/course-policy.json"
NO_VISUAL_DESCRIPTION = "__VISION_NO_DESCRIPTION__"


def load_policy(path=DEFAULT_POLICY):
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(policy.get("student_source_groups"), list) or not isinstance(policy.get("lecture_topics"), list):
        raise ValueError("Policy must specify student_source_groups and lecture_topics lists")
    bounds = policy.get("textbook_student_chapters")
    if not isinstance(bounds, list) or len(bounds) != 2 or any(type(x) is not int for x in bounds) or bounds[0] > bounds[1]:
        raise ValueError("Policy must specify valid textbook_student_chapters bounds")
    if not isinstance(policy.get("held_out_chapters"), dict) or any(x not in {"validation", "test"} for x in policy["held_out_chapters"].values()):
        raise ValueError("Invalid held_out_chapters in policy")
    return policy


def digest(value):
    return hashlib.sha256(value).hexdigest()


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def describe_page(page, model, url, backend="ollama", include_page=False):
    """Prefer substantial embedded-image crops, falling back to the whole page."""
    rectangles = []
    seen = set()
    minimum_area = page.rect.width * page.rect.height * 0.01
    for image in page.get_images(full=True):
        for rect in page.get_image_rects(image[0]):
            rect = rect & page.rect
            key = tuple(round(value, 1) for value in rect)
            if rect.width >= 50 and rect.height >= 50 and rect.get_area() >= minimum_area and key not in seen:
                seen.add(key)
                rectangles.append(rect)
    if not rectangles:
        rectangles = [page.rect]
    elif include_page:
        # A page can contain vector charts outside its embedded raster images.
        rectangles.append(page.rect)
    descriptions = []
    for index, rect in enumerate(rectangles, 1):
        image = page.get_pixmap(clip=rect, dpi=150, alpha=False).tobytes("png")
        description = describe_image(image, "image/png", model, url, backend)
        if description:
            descriptions.append(f"Visual region {index}: {description}")
    return "\n\n".join(descriptions)


def units(path, tessdata, previews, vision="off", vision_model=None, vision_url=None, extract_tables=False, vision_backend="ollama"):
    if path.suffix.lower() == ".pdf":
        import pymupdf
        with pymupdf.open(path) as doc:
            if doc.needs_pass:
                raise ValueError(f"Encrypted PDF requires unlocking: {path}")
            repeated = repeated_page_margins(doc)
            for number, page in enumerate(doc, 1):
                text = clean_page_margins(page, page.get_text(sort=True), repeated, number)
                method = "native"
                has_images = bool(page.get_images())
                has_drawings = bool(page.get_drawings())
                visual = has_images or has_drawings
                if len(re.sub(r"\s", "", text)) < 35 and (has_images or (has_drawings and not text.strip())):
                    ocr = page.get_textpage_ocr(full=True, dpi=200, language="eng", tessdata=tessdata)
                    candidate = ocr.extractText()
                    if len(candidate.strip()) > len(text.strip()):
                        text, method = candidate, "ocr"
                if (visual and (len(text.split()) < 20 or method == "ocr")) or has_equation(text) or suspicious_text(text):
                    previews.mkdir(parents=True, exist_ok=True)
                    page.get_pixmap(matrix=pymupdf.Matrix(1.25, 1.25)).save(previews / f"{number}.png")
                vision_attempted = vision == "all" or (vision == "visual" and visual)
                if vision_attempted:
                    description = describe_page(page, vision_model, vision_url, vision_backend, include_page=True) if vision == "all" else describe_page(page, vision_model, vision_url, vision_backend)
                else:
                    description = ""
                if vision_attempted and visual and not description:
                    description = NO_VISUAL_DESCRIPTION
                if description:
                    previews.mkdir(parents=True, exist_ok=True)
                    page.get_pixmap(dpi=150, alpha=False).save(previews / f"{number}.png")
                table_results = list(tables_on_page(page)) if extract_tables else []
                yield "page", number, text, method, visual, description, table_results
    elif path.suffix.lower() == ".ipynb":
        for number, cell in notebook_cells(path):
            descriptions = []
            missing_description = False
            if vision != "off":
                for output_number, output in enumerate(cell.get("outputs", []), 1):
                    data = output.get("data", {})
                    mime = next((kind for kind in ("image/png", "image/jpeg") if kind in data), None)
                    if not mime:
                        continue
                    image = base64.b64decode(re.sub(r"\s+", "", notebook_text(data[mime])), validate=True)
                    preview = previews / f"{number}.png"
                    if not preview.is_file():
                        import pymupdf
                        previews.mkdir(parents=True, exist_ok=True)
                        pix = pymupdf.Pixmap(image)
                        if pix.n > 4:
                            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                        pix.save(preview)
                    description = describe_image(image, mime, vision_model, vision_url, vision_backend)
                    if description:
                        descriptions.append(f"Output {output_number}: {description}")
                    else:
                        missing_description = True
            description = "\n\n".join(descriptions) if descriptions else (NO_VISUAL_DESCRIPTION if missing_description else "")
            yield "cell", number, notebook_text(cell.get("source", "")), cell["cell_type"], bool(descriptions or missing_description), description, []
            if cell["cell_type"] == "code":
                output = "\n".join(notebook_outputs(cell))
                if output:
                    yield "cell", number, output, "cell_output", False, "", []
    else:
        yield "document", 1, path.read_text(), "markdown", False, "", []


def passages(text, code):
    if code:
        yield text
        return
    yield from structured_passages(text)


def output_passages(text, limit=4000):
    """Bound each saved-output chunk, even for long unbroken lines."""
    for start in range(0, len(text), limit):
        yield "Recorded notebook output (may be stale):\n" + text[start:start + limit]


def process(source, out, public_pdf, tessdata, vision="off", vision_model="qwen2.5vl:3b", vision_url="http://127.0.0.1:11434", extract_visuals="off", policy=None, extract_tables=False, previous=None, vision_backend="ollama"):
    policy = policy if policy is not None else load_policy()
    single = source.is_file()
    paths = [source] if single else sorted(p for p in source.rglob("*") if p.is_file()
                                            and p.suffix.lower() in {".pdf", ".ipynb", ".md"})
    if not paths:
        raise ValueError("No supported sources found")
    if single and source.suffix.lower() not in {".pdf", ".ipynb", ".md"}:
        raise ValueError("Expected PDF, notebook or Markdown")
    db = sqlite3.connect(out / "course.sqlite")
    db.execute("CREATE VIRTUAL TABLE passages USING fts5(text, source UNINDEXED, location UNINDEXED, tokenize='porter unicode61')")
    counts = Counter()
    seen = set()
    code_files = [Path(__file__), ROOT / "rag_ingestion/preprocessing/cleaning.py", ROOT / "rag_ingestion/loaders/notebook_loader.py", ROOT / "rag_ingestion/extractors/prepared_tables.py", ROOT / "rag_ingestion/extractors/visual_assets.py"]
    fingerprint = digest(b"".join(p.read_bytes() for p in code_files))
    tessfile = Path(tessdata) / "eng.traineddata" if tessdata else None
    tess_signature = digest(tessfile.read_bytes()) if tessfile and tessfile.is_file() else None
    import pymupdf
    options = dict(fingerprint=fingerprint, pymupdf=pymupdf.__version__, tessdata=tess_signature,
                   visuals=extract_visuals, tables=extract_tables, vision=vision, vision_model=vision_model, vision_url=vision_url, vision_backend=vision_backend)
    prior_manifest = {}
    if previous and (previous / "manifest.jsonl").is_file():
        prior_manifest = {row["source"]: row["sha256"] for row in (json.loads(line) for line in (previous / "manifest.jsonl").read_text().splitlines())}
    current_sources = set()
    with (out / "records.jsonl").open("w") as records, (out / "manifest.jsonl").open("w") as manifest, (out / "review.jsonl").open("w") as review, (out / "visual_assets.jsonl").open("w") as assets:
        splits = {name: (out / f"lm_{name}.jsonl").open("w") for name in ("train", "validation", "test")}
        try:
            for path in paths:
                source_id = path.name if single else path.relative_to(source).as_posix()
                current_sources.add(source_id)
                group = source_id.split("/")[0]
                public = public_pdf if single else group in policy["student_source_groups"]
                checksum = digest(path.read_bytes())
                chapter = re.fullmatch(r"Lectures/chapter ([0-9]+)\.pdf", source_id)
                lecture_number = int(chapter[1]) if chapter else None
                topics = policy["lecture_topics"]
                topic = topics[lecture_number] if lecture_number is not None and lecture_number < len(topics) else path.stem
                textbook = source_id == policy.get("textbook_source")
                book_chapter = 0
                stats = Counter()
                preview_dir = out / "previews" / checksum
                asset_dir = out / "visual_assets" / checksum
                extraction_key = cache_key(source_id, checksum, options)
                cached = restore(previous, out, extraction_key, preview_dir, asset_dir) if vision == "off" else None
                if cached and tess_signature is None and any(unit[3] == "ocr" for unit in cached["units"]):
                    cached = None
                if cached:
                    extracted_units, extracted_assets = cached["units"], cached["assets"]
                    stats["files_reused"] += 1
                else:
                    try:
                        extracted_units = list(units(path, tessdata, preview_dir, vision, vision_model, vision_url, extract_tables, vision_backend))
                        extracted_assets = list(extract_visual_assets(path, asset_dir, extract_visuals)) if extract_visuals != "off" else []
                    except Exception as exc:
                        raise RuntimeError(f"Failed to extract {source_id}: {exc}") from exc
                    stats["files_extracted"] += 1
                if digest(path.read_bytes()) != checksum:
                    raise RuntimeError(f"Source changed during extraction: {source_id}")
                stats["files_added" if source_id not in prior_manifest else "files_changed" if prior_manifest[source_id] != checksum else "files_unchanged"] += 1
                year_match = re.search(r"20\d{2}-20\d{2}", source_id)
                year = year_match.group() if year_match else None
                audiences = {}
                code_cells = set()
                asset_ids = {}
                for asset_location, name, mime, asset_kind, bbox, details in extracted_assets:
                    identifier = visual_id(source_id, asset_location, asset_kind, bbox, details.get("output_number"))
                    asset_ids.setdefault(asset_location, []).append(identifier)
                text_ids = {}
                for kind, number, raw, method, visual, description, tables in extracted_units:
                    stats["units"] += 1
                    code = method == "code"
                    text = raw.strip("\n") if code or method == "cell_output" else clean_text(raw)
                    if kind == "page":
                        stats["pages"] += 1
                        if method == "ocr":
                            stats["ocr_pages"] += 1
                        if visual:
                            stats["visual_pages"] += 1
                    if not text.strip():
                        stats["empty_units"] += 1
                    if textbook:
                        heading = re.match(r"Chapter\s+(\d+)\s+(.+?)\s+In which\b", " ".join(text.split()))
                        if heading:
                            book_chapter = int(heading[1])
                            topic = heading[2]
                    lower, upper = policy["textbook_student_chapters"]
                    eligible = public and (not textbook or lower <= book_chapter <= upper)
                    split = policy["held_out_chapters"].get(str(book_chapter if textbook else lecture_number), "train")
                    location = f"{kind} {number}"
                    if method == "code" and text.strip():
                        code_cells.add(location)
                    audiences[location] = "student" if eligible else ("supplementary" if public else "restricted")
                    preview = preview_dir / f"{number}.png"
                    preview_ref = str(preview.relative_to(out)) if preview.is_file() else None
                    if kind == "page" and has_equation(text):
                        write_row(review, dict(source=source_id, location=location, method=method, preview=preview_ref,
                                               reason="verify mathematical symbols and equation layout against original"))
                        stats["review"] += 1
                        stats["equation_pages"] += 1
                    if kind == "page" and suspicious_text(text):
                        write_row(review, dict(source=source_id, location=location, method=method, preview=preview_ref,
                                               reason="unmapped or replacement characters; verify against original"))
                        stats["review"] += 1
                    for table_index, (bbox, table_text) in enumerate(tables):
                        table_id = digest(f"{source_id}|{location}|table|{table_index}".encode())
                        write_row(records, dict(id=table_id, source=source_id, location=location, topic=topic,
                            method="table", content_type="table", visual=True, bbox=bbox,
                            source_type=group if not single else path.suffix[1:], year=year, preview=preview_ref,
                            audience=audiences[location], text=table_text))
                        stats["records"] += 1
                        stats["tables"] += 1
                        if eligible:
                            db.execute("INSERT INTO passages VALUES(?,?,?)", (table_text, source_id, location))
                            stats["indexed"] += 1
                        write_row(review, dict(source=source_id, location=location, method="table", bbox=bbox,
                                               reason="verify detected table and cell alignment against original"))
                        stats["review"] += 1
                    if description == NO_VISUAL_DESCRIPTION:
                        write_row(review, dict(source=source_id, location=location, method="vision", preview=preview_ref,
                                               reason="vision model returned no description for detected visual; inspect original"))
                        stats["review"] += 1
                        stats["vision_missing"] += 1
                    elif description:
                        caption = "Visual description (model generated; unverified): " + description
                        write_row(records, dict(id=digest(f"{source_id}|{location}|vision".encode()), source=source_id,
                            location=location, topic=topic, method="vision", visual=True,
                            content_type=classify_record(kind, "vision"),
                            review_status="unverified",
                            source_type=group if not single else path.suffix[1:], year=year, preview=preview_ref,
                            audience="student" if eligible else ("supplementary" if public else "restricted"),
                            visual_asset_ids=asset_ids.get(location, []), text=caption))
                        stats["records"] += 1
                        stats["vision"] += 1
                        if eligible:
                            db.execute("INSERT INTO passages VALUES(?,?,?)", (caption, source_id, location))
                            stats["indexed"] += 1
                    if method == "ocr" or not text.strip() or visual and len(text.split()) < 20:
                        write_row(review, dict(source=source_id, location=location, method=method, preview=preview_ref,
                                               reason="empty" if not text.strip() else "check visual or OCR against original"))
                        stats["review"] += 1
                    if not text.strip():
                        continue
                    parts = output_passages(text) if method == "cell_output" else passages(text, code)
                    for i, part in enumerate(parts):
                        record_key = f"{source_id}|{location}|{method}|{i}" if method == "cell_output" else f"{source_id}|{location}|{i}"
                        row = dict(id=digest(record_key.encode()), source=source_id,
                                   location=location, topic=topic, method=method, visual=visual,
                                   content_type=classify_record(kind, method),
                                   source_type=group if not single else path.suffix[1:], year=year, preview=preview_ref,
                                   audience="student" if eligible else ("supplementary" if public else "restricted"), text=part)
                        if method == "cell_output":
                            row["parent_location"] = location
                            if location in code_cells:
                                row["parent_record_id"] = digest(f"{source_id}|{location}|0".encode())
                        write_row(records, row)
                        text_ids.setdefault(location, []).append(row["id"])
                        stats["records"] += 1
                        if eligible:
                            db.execute("INSERT INTO passages VALUES(?,?,?)", (part, source_id, location))
                            stats["indexed"] += 1
                        key = digest(" ".join(part.casefold().split()).encode())
                        if eligible and method not in {"ocr", "cell_output"} and len(part.split()) >= 35 and key not in seen:
                            seen.add(key)
                            write_row(splits[split], dict(text=part, source=source_id, location=location))
                            stats[f"lm_{split}"] += 1
                if extract_visuals != "off":
                    for location, name, mime, kind, bbox, details in extracted_assets:
                        relative = (asset_dir / name).relative_to(out).as_posix()
                        write_row(assets, dict(id=visual_id(source_id, location, kind, bbox, details.get("output_number")),
                                               source=source_id, location=location, path=relative, mime_type=mime,
                                               kind=kind, bbox=bbox, bbox_coordinate_system="pdf_points_top_left" if bbox else None,
                                               related_text_ids=text_ids.get(location, []), **details,
                                               audience=audiences[location], source_sha256=checksum))
                        stats["visual_assets"] += 1
                save(out, extraction_key, extracted_units, extracted_assets, preview_dir, asset_dir)
                write_row(manifest, dict(source=source_id, sha256=checksum, topic=topic, student_access=public, **stats))
                counts.update(stats)
                counts["files"] += 1
                print(f"{source_id}: {stats['records']} records", flush=True)
        finally:
            for f in splits.values():
                f.close()
            db.commit()
            db.close()
    counts["files_deleted"] = len(set(prior_manifest) - current_sources)
    (out / "changes.json").write_text(json.dumps({"deleted": sorted(set(prior_manifest) - current_sources)}, indent=2), encoding="utf-8")
    return counts


def write_quality_report(out, counts):
    hashes, content_types, reasons = Counter(), Counter(), Counter()
    short_count = 0
    with (out / "records.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            hashes[digest(" ".join(row["text"].casefold().split()).encode())] += 1
            content_types[row.get("content_type", "unknown")] += 1
            short_count += len(row["text"].split()) < 10
    with (out / "review.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            reasons[json.loads(line)["reason"]] += 1
    report = {"status": "complete", "counts": dict(counts),
              "content_types": dict(content_types), "review_reasons": dict(reasons),
              "short_records_under_10_words": short_count,
              "duplicate_normalized_records": sum(n - 1 for n in hashes.values() if n > 1),
              "changes": json.loads((out / "changes.json").read_text()),
              "review_file": "review.jsonl", "source_manifest": "manifest.jsonl"}
    (out / "quality_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--student", action="store_true", help="Approve a single input for tutoring and LM export")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY, help="Course access and split configuration JSON")
    parser.add_argument("--vision", choices=("off", "visual", "all"), default="off", help="Describe detected visual PDF pages or all pages")
    parser.add_argument("--vision-backend", choices=("ollama", "llama"), default="ollama", help="Vision server API")
    parser.add_argument("--extract-visuals", choices=("off", "detected", "all"), default="off", help="Save notebook images and detected or all PDF page renders")
    parser.add_argument("--extract-tables", action="store_true", help="Detect PDF tables and include reviewable table records")
    parser.add_argument("--incremental", action="store_true", help="Reuse matching extraction artifacts from the current snapshot")
    parser.add_argument("--vision-model", default=None)
    parser.add_argument("--vision-url", default=None, help="Vision server root URL")
    args = parser.parse_args()
    if args.source.resolve() != (ROOT / "data/raw").resolve() and args.output.resolve() == OUTPUT.resolve():
        parser.error("Use --output for a separate corpus to preserve the course index")
    if args.student and not args.source.is_file():
        parser.error("--student applies to a single input")
    args.output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=args.output))
    default_data = Path(sys.prefix) / "share/tessdata"
    tessdata = os.environ.get("TESSDATA_PREFIX") or (str(default_data) if default_data.exists() else None)
    try:
        policy = load_policy(args.policy)
        previous = (args.output / "current").resolve() if args.incremental and (args.output / "current").exists() else None
        vision_model = args.vision_model or ("local" if args.vision_backend == "llama" else os.getenv("VISION_MODEL", "qwen2.5vl:3b"))
        vision_url = args.vision_url or ("http://127.0.0.1:18082" if args.vision_backend == "llama" else os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"))
        counts = process(args.source, run, args.student, tessdata, args.vision, vision_model, vision_url, args.extract_visuals, policy, args.extract_tables, previous, args.vision_backend)
        if args.source.resolve() == (ROOT / "data/raw").resolve():
            from .exercise_pairs import export_candidates
            counts["annotation_candidates"] = export_candidates(run)
        write_quality_report(run, counts)
        (run / "summary.json").write_text(json.dumps(counts, indent=2))
        link = args.output / (run.name + ".link")
        link.symlink_to(run.name)
        os.replace(link, args.output / "current")
    except BaseException as exc:
        (args.output / "last-failure.json").write_text(json.dumps({"status": "failed", "source": str(args.source), "error": str(exc)}, indent=2), encoding="utf-8")
        shutil.rmtree(run)
        raise
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
