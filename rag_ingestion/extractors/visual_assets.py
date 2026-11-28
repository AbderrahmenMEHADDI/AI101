"""Preserve PDF page images and notebook visual outputs for later analysis."""
import base64
import re

from ..loaders.notebook_loader import cells, text_value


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
                yield f"page {page.number + 1}", name, "image/png", "pdf_page"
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
                    yield f"cell {cell_number}", name, mime, "notebook_output"
                    break
