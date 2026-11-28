"""Preserve PDF page images and notebook visual outputs for later analysis."""
import base64
import re
import hashlib
import json

from ..loaders.notebook_loader import cells, text_value


def visual_id(source, location, kind, bbox=None, output_number=None):
    """Identify a visual placement within a document, independently of filenames."""
    coords = [round(float(value), 2) for value in bbox] if bbox is not None else None
    value = json.dumps([source, location, kind, coords, output_number], ensure_ascii=False)
    return hashlib.sha256(value.encode()).hexdigest()


def embedded_regions(page):
    """Find distinct, nonempty placed raster image regions on a PDF page."""
    seen = set()
    for image in page.get_images(full=True):
        for rect in page.get_image_rects(image[0]):
            rect = rect & page.rect
            key = tuple(round(float(value), 2) for value in rect)
            if rect.width > 0 and rect.height > 0 and key not in seen:
                seen.add(key)
                yield rect


def nearby_text(page, rect, max_chars=1600):
    """Capture nearby native-text blocks, with coordinates retained in the asset."""
    blocks = []
    for block in page.get_text("blocks"):
        if len(block) < 5 or not str(block[4]).strip():
            continue
        x0, y0, x1, y1 = block[:4]
        if x1 <= x0 or y1 <= y0:
            continue
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        dx = max(rect.x0 - cx, 0, cx - rect.x1)
        dy = max(rect.y0 - cy, 0, cy - rect.y1)
        blocks.append((dx * dx + dy * dy, y0, str(block[4]).strip()))
    selected = sorted(blocks)[:3]
    return "\n\n".join(item[2] for item in sorted(selected, key=lambda item: item[1]))[:max_chars]


def extract_visual_assets(path, asset_dir, mode):
    if path.suffix.lower() == ".pdf":
        import pymupdf
        with pymupdf.open(path) as doc:
            for page in doc:
                if mode == "detected" and not (page.get_images() or page.get_drawings()):
                    continue
                asset_dir.mkdir(parents=True, exist_ok=True)
                name = f"page-{page.number + 1}.png"
                page.get_pixmap(dpi=150, alpha=False).save(asset_dir / name)
                yield f"page {page.number + 1}", name, "image/png", "pdf_page", list(page.rect), {"nearby_text": page.get_text(sort=True)[:1600]}
                for number, rect in enumerate(embedded_regions(page), 1):
                    crop = f"page-{page.number + 1}-image-{number}.png"
                    page.get_pixmap(clip=rect, dpi=150, alpha=False).save(asset_dir / crop)
                    yield f"page {page.number + 1}", crop, "image/png", "pdf_image_crop", list(rect), {"nearby_text": nearby_text(page, rect)}
    elif path.suffix.lower() == ".ipynb":
        for cell_number, cell in cells(path):
            for output_number, output in enumerate(cell.get("outputs", []), 1):
                data = output.get("data", {})
                for mime, extension in (("image/png", "png"), ("image/jpeg", "jpg"), ("image/svg+xml", "svg")):
                    if mime not in data:
                        continue
                    value = text_value(data[mime])
                    content = value.encode("utf-8") if extension == "svg" else base64.b64decode(re.sub(r"\s+", "", value), validate=True)
                    asset_dir.mkdir(parents=True, exist_ok=True)
                    name = f"cell-{cell_number}-output-{output_number}.{extension}"
                    (asset_dir / name).write_bytes(content)
                    yield f"cell {cell_number}", name, mime, "notebook_output", None, {"output_number": output_number, "nearby_text": text_value(cell.get("source", ""))[:1600]}
                    break
