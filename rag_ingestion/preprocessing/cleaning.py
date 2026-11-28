"""Conservative cleaning and structure-aware passage splitting."""
import re
import unicodedata
from collections import Counter
from math import ceil


def clean_text(text):
    # NFC preserves superscripts and other mathematical compatibility characters.
    return unicodedata.normalize("NFC", text.replace("\x00", "").replace("\u00ad", "")).strip()


def has_equation(text):
    return bool(re.search(r"[∑∫√∂∇≤≥≠≈∞∈∀∃⁰¹²³⁴⁵⁶⁷⁸⁹]|[\w)\]]\s*(?:=|[<>])\s*[\w(\-]", text))


def suspicious_text(text):
    return "\ufffd" in text or bool(re.search(r"[\ue000-\uf8ff]", text))


def repeated_page_margins(document):
    """Find exact single-line text repeated in top/bottom margins of most pages."""
    if len(document) < 3:
        return set()
    counts = Counter()
    for page in document:
        candidates = set()
        for block in page.get_text("blocks"):
            if len(block) < 5:
                continue
            text = block[4].strip()
            if ("\n" not in text and 2 <= len(text) <= 120 and not has_equation(text)
                    and (block[1] < page.rect.height * 0.1 or block[3] > page.rect.height * 0.9)):
                candidates.add(text)
        counts.update(candidates)
    threshold = max(3, ceil(len(document) * 0.6))
    return {text for text, count in counts.items() if count >= threshold}


def clean_page_margins(page, text, repeated, page_number):
    """Remove repeated margin lines and exact page numbers only at text boundaries."""
    removable = set(repeated)
    for block in page.get_text("blocks"):
        if (len(block) >= 5 and block[3] > page.rect.height * 0.9
                and block[4].strip() == str(page_number)):
            removable.add(str(page_number))
    lines = text.splitlines()
    while lines and (not lines[0].strip() or lines[0].strip() in removable):
        lines.pop(0)
    while lines and (not lines[-1].strip() or lines[-1].strip() in removable):
        lines.pop()
    return "\n".join(lines)


def passages(text, max_words=300):
    """Keep paragraphs together and preserve line breaks within each chunk."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunk, size = [], 0
    for paragraph in paragraphs:
        words = list(re.finditer(r"\S+", paragraph))
        if len(words) > max_words:
            if chunk:
                yield "\n\n".join(chunk)
                chunk, size = [], 0
            for start in range(0, len(words), max_words):
                segment = words[start:start + max_words]
                yield paragraph[segment[0].start():segment[-1].end()]
        else:
            if chunk and size + len(words) > max_words:
                yield "\n\n".join(chunk)
                chunk, size = [], 0
            chunk.append(paragraph)
            size += len(words)
    if chunk:
        yield "\n\n".join(chunk)
