"""Google Drive -> parse -> chunk -> embed -> save. Only new and changed files are read again."""

import numpy as np
import requests

import config as C
from connectors import google_drive
from embedding.embedder import embed
from processing import chunker, parser
from search import index


def in_folder(f, name):
    return name in f["folder"].lower().split("/")


def _read(s, f):
    """([(page, chunk text)], warnings) for one file. ValueError means: skip this file, and this is why."""
    if f["mimeType"] not in parser.SUPPORTED:
        raise ValueError("only PDF, Google Docs, Word and TXT files are read")
    if int(f.get("size", 0)) > C.MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"larger than {C.MAX_FILE_MB} MB")
    try:
        data = google_drive.download(s, f)
    except requests.HTTPError as e:
        raise ValueError(f"Drive refused the download ({e.response.status_code})")
    blocks, warnings = parser.parse(data, f["mimeType"])
    return chunker.split(blocks), warnings


def run(s, folder):
    """Make the index match the Drive folder, and report what happened to each file."""
    old_rows, old_vectors, _ = index.load()
    before = {}  # doc_id -> its places in the old index
    for i, r in enumerate(old_rows):
        before.setdefault(r["doc_id"], []).append(i)
    known = {r["chunk_text"]: old_vectors[i] for i, r in enumerate(old_rows)}  # text that did not change keeps its vector
    first_copy, rows = {}, []
    report = {"indexed": [], "unchanged": [], "renamed": [], "removed": [], "skipped": [], "warnings": []}

    # Archived files come last, so if the same file is saved twice, the archived copy is the one left out.
    files = sorted(google_drive.list_files(s, folder["id"]), key=lambda f: in_folder(f, C.ARCHIVE_FOLDER))
    for f in files:
        name = f["name"]
        mine = before.pop(f["id"], [])
        version = f.get("md5Checksum") or f["modifiedTime"]  # a Google Doc has no checksum
        info = {"doc_id": f["id"], "file_name": name, "source": "gdrive", "folder": f["folder"],
                "link": f.get("webViewLink"), "version": version}
        try:
            if in_folder(f, C.RESTRICTED_FOLDER):
                raise ValueError("in a restricted folder")
            if first_copy.setdefault(version, name) != name and "md5Checksum" in f:
                raise ValueError(f"same content as {first_copy[version]}")
            if mine and old_rows[mine[0]]["version"] == version:
                rows += [{**old_rows[i], **info} for i in mine]
                was = old_rows[mine[0]]["file_name"]
                report["unchanged"].append(name) if was == name else report["renamed"].append(f"{was} -> {name}")
                continue
            chunks, warnings = _read(s, f)
        except ValueError as e:
            report["skipped"].append({"file": name, "reason": str(e)})
            continue
        rows += [{**info, "page": page, "chunk_text": text} for page, text in chunks]
        report["indexed"].append(name)
        report["warnings"] += [{"file": name, "warning": w} for w in warnings]

    new = list(dict.fromkeys(r["chunk_text"] for r in rows if r["chunk_text"] not in known))
    if new:
        known.update(zip(new, embed(new, "document")))
    vectors = np.array([known[r["chunk_text"]] for r in rows]) if rows else np.zeros((0, 1), "float32")
    index.save(rows, vectors, folder)
    report["removed"] = [old_rows[places[0]]["file_name"] for places in before.values()]
    return {**report, "chunks": len(rows), "newly_embedded": len(new)}
