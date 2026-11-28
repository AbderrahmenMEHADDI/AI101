"""Detect and preserve PDF tables using PyMuPDF's page-level table finder."""


def tables_on_page(page):
    """Yield a bounding box and Markdown representation for each detected table."""
    for table in page.find_tables().tables:
        rows = table.extract()
        if not rows or len(rows) < 2 or any(row is None for row in rows) or max((len(row) for row in rows), default=0) < 2:
            continue
        width = max(len(row) for row in rows)
        cleaned = [[str(cell or "").replace("|", "\\|").replace("\n", " ").strip()
                    for cell in list(row) + [None] * (width - len(row))] for row in rows]
        nonempty = [i for i in range(width) if any(row[i] for row in cleaned)]
        cleaned = [[row[i] for i in nonempty] for row in cleaned]
        width = len(nonempty)
        if width < 2:
            continue
        if not any(cell for row in cleaned for cell in row):
            continue
        lines = ["| " + " | ".join(cleaned[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
        lines.extend("| " + " | ".join(row) + " |" for row in cleaned[1:])
        yield tuple(table.bbox), "\n".join(lines)
