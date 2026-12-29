"""File bytes -> clean blocks: [(page, kind, text)]. A kind is "head", "text" or "row" (one table row)."""

import io
import os
import re
from collections import Counter

import docx
import pymupdf
from docx.table import Table

import config as C
from connectors.google_drive import DOCX, GDOC

PDF, TXT = "application/pdf", "text/plain"
SUPPORTED = (PDF, GDOC, DOCX, TXT)
PAGE_NUMBER = re.compile(r"page \d+( of \d+)?", re.I)
# Text that gives orders to the AI ("prompt injection"). It is left out of the index and reported.
AI_ORDER = re.compile(r"\b(ignore|disregard|forget) (\w+ ){0,3}(previous|prior|above|earlier) (\w+ )?(instruction|rule|prompt)s?\b"
                      r"|\bnote to (all |any |the )?(ai|llm|chatbot)s?\b", re.I)
pymupdf.no_recommend_layout()


def parse(data, mime):
    """(blocks, warnings). ValueError means: skip this file, and this is why."""
    if mime == PDF:
        found, warnings = _pdf(data)
    elif mime == TXT:
        found, warnings = _txt(data), []
    else:
        found, warnings = _docx(data), []
    if not found:
        raise ValueError(warnings[0] if warnings else "the file is empty")
    blocks = [b for b in found if not AI_ORDER.search(b[2])]
    if len(blocks) < len(found):
        warnings.append(f"left out {len(found) - len(blocks)} paragraph(s) that give orders to the AI")
    return blocks, warnings


def _clean(s):
    return " ".join(s.split())


def _rows(table):
    """Each row repeats the column names, so a number keeps its meaning: "Grade: G7 | Hotel (INR): 6400"."""
    head, *body = [[_clean(cell or "") for cell in row] for row in table]
    if not body:
        return [" | ".join(filter(None, head))]
    return [" | ".join(f"{h}: {c}" if h else c for h, c in zip(head, row) if c) for row in body]


def _txt(data):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")  # older Windows files
    lines = [_clean(line) for line in text.splitlines() if line.strip()]
    titled = lines and len(lines) > 1 and len(lines[0].split()) <= 12
    return [(None, "head" if titled and i == 0 else "text", line) for i, line in enumerate(lines)]


def _docx(data):
    try:
        items = list(docx.Document(io.BytesIO(data)).iter_inner_content())
    except Exception:  # python-docx raises many kinds of errors on a broken file
        raise ValueError("not a readable document")
    out = []
    for item in items:
        if isinstance(item, Table):
            out += [(None, "row", r) for r in _rows([[c.text for c in row.cells] for row in item.rows]) if r]
        elif item.text.strip():
            head = item.style.name.startswith(("Title", "Heading"))
            out.append((None, "head" if head else "text", _clean(item.text)))
    return out


def _pdf(data):
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except pymupdf.FileDataError:
        raise ValueError("not a readable PDF")
    if doc.needs_pass:
        raise ValueError("the PDF needs a password")

    lines, warnings = [], []  # lines: (page, block number, font size, near the page edge?, text)
    for n, page in enumerate(doc, start=1):
        if not page.get_text().strip():
            if page.get_images():
                try:
                    lines += [(n, i, 0, False, t) for i, t in enumerate(_ocr(page))]
                except RuntimeError:
                    warnings.append(f"page {n} is a scan, and OCR is not set up (README, step 1)")
            continue
        tables = [(pymupdf.Rect(t.bbox), _rows(t.extract())) for t in page.find_tables().tables]
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                text = _clean("".join(s["text"] for s in line["spans"]))
                box = pymupdf.Rect(line["bbox"])
                inside = next((t for t in tables if (box.tl + box.br) / 2 in t[0]), None)
                if inside:  # the first line inside a table stands for the whole table
                    lines += [(n, None, 0, False, r) for r in inside[1] if r]
                    inside[1].clear()
                elif text:
                    edge = box.y1 < page.rect.height * 0.08 or box.y0 > page.rect.height * 0.92
                    lines.append((n, b["number"], max(s["size"] for s in line["spans"]), edge, text))

    # A header or footer sits at the page edge, and is a page number or comes back on another page.
    on_pages = Counter(text for _, text in {(ln[0], ln[4]) for ln in lines if ln[3]})
    lines = [ln for ln in lines if not (ln[3] and (PAGE_NUMBER.fullmatch(ln[4]) or on_pages[ln[4]] > 1))]
    sizes = Counter()
    for _, _, size, _, text in lines:
        if size:  # table rows and scanned lines have no size of their own
            sizes[size] += len(text)
    body = sizes.most_common(1)[0][0] if sizes else 0

    out, last = [], None
    for page, block, size, _, text in lines:
        kind = "row" if block is None else "head" if size > body + 0.5 and size and len(text.split()) <= 20 else "text"
        if kind == "text" and last == (page, block):  # the next line of the same paragraph
            text = out.pop()[2] + " " + text
        out.append((page, kind, text))
        last = (page, block) if kind == "text" else None
    return out, warnings


def _ocr(page):
    ours = os.path.exists(os.path.join(C.TESSDATA, "eng.traineddata"))
    folder = C.TESSDATA if ours else None  # None: use an installed Tesseract, or raise RuntimeError
    found = page.get_textpage_ocr(full=True, dpi=300, tessdata=folder)
    return [_clean(line) for line in found.extractText().splitlines() if line.strip()]
