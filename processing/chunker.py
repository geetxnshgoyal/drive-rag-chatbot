"""Blocks -> chunks: [(page, text)]."""

import re
from itertools import groupby

import config as C

SENTENCE_END = re.compile(r"(?<=[^\d][.!?])\s+")


def _pieces(kind, text, size):
    """A table row is never cut. Other text is cut into sentences, and a very long sentence into parts."""
    if kind == "row":
        return [text]
    words = [s.split() for s in SENTENCE_END.split(text)]
    return [" ".join(w[i:i + size]) for w in words for i in range(0, len(w), size)]


def split(blocks, size=None):
    """Chunks of about `size` words. Each one starts with the document's title and the heading it is under.

    A new section starts a new chunk, unless the chunk is less than half full. A paragraph that is cut
    repeats its last sentence, so the next chunk still makes sense alone. A table too long for one chunk
    gets one chunk per row, so a question about one row finds exactly that row.
    """
    size = size or C.CHUNK_WORDS
    long_rows = set()
    for kind, group in groupby(range(len(blocks)), key=lambda i: blocks[i][1]):
        rows = list(group)
        if kind == "row" and sum(len(blocks[i][2].split()) for i in rows) > size:
            long_rows.update(rows)
    out, lines, count, start = [], [], 0, None
    title, head, waiting = None, None, []  # waiting: headings with no text below them yet

    def close():
        nonlocal lines, count
        if lines:
            out.append((start, "\n".join(lines)))
        lines, count = [], 0

    def add(page, piece, repeat=()):
        nonlocal lines, count, start, waiting
        if not lines:
            start = page
            lines = [t for t in dict.fromkeys([title, *(waiting or [head])]) if t] + list(repeat)
        else:
            lines += waiting
        lines += piece
        waiting = []
        count += sum(len(t.split()) for t in [*repeat, *piece])

    for i, (page, kind, text) in enumerate(blocks):
        if i in long_rows:
            close()
        if kind == "head":
            if count > size / 2:
                close()
            title, head = title or text, text
            waiting.append(text)
            continue
        before = []
        for piece in _pieces(kind, text, size):
            repeat = []
            if count and count + len(piece.split()) > size:
                close()
                repeat = [t for t in before if len(t.split()) <= size / 3]
            add(page, [piece], repeat)
            before = [piece]
    if waiting:
        add(blocks[-1][0], [])
    close()
    return out
