"""The saved index. Each chunk is one row (its text and metadata) and one vector."""

import json
import math
import os
import re
from collections import Counter

import faiss
import numpy as np

import config as C


def save(rows, vectors, folder):
    """`folder` is saved in the same file, so the index always knows which Drive folder it holds."""
    os.makedirs(os.path.dirname(C.INDEX_FILE) or ".", exist_ok=True)
    tmp = C.INDEX_FILE + ".tmp.npz"
    np.savez(tmp, rows=json.dumps(rows), vectors=vectors, folder=json.dumps(folder))
    os.replace(tmp, C.INDEX_FILE)  # a crash while saving keeps the old index


def load():
    if not os.path.exists(C.INDEX_FILE):
        return [], np.zeros((0, 1), "float32"), None
    with np.load(C.INDEX_FILE) as z:
        return json.loads(str(z["rows"])), z["vectors"], json.loads(str(z["folder"])) if "folder" in z else None


def _words(text):
    return set(re.findall(r"\w+(?:-\w+)*", text.lower().replace("_", " ")))  # sop-sec-014 stays one word


class Index:
    def __init__(self):
        self.rows, vectors, self.folder = load()
        self.faiss = faiss.IndexFlatIP(vectors.shape[1])  # exact search: inner product of unit vectors = cosine
        self.faiss.add(vectors)
        self.words = [_words(r["file_name"] + " " + r["chunk_text"]) for r in self.rows]
        found_in = Counter(w for words in self.words for w in words)
        self.weight = {w: math.log(len(self.rows) / n) for w, n in found_in.items()}  # rare words count more

    def search(self, query, vector, keep):
        """(best rows, similarity of the closest one). `keep(row)` says which rows may be used at all."""
        ids = [i for i, r in enumerate(self.rows) if keep(r)]
        if not ids:
            return [], 0.0
        only = faiss.SearchParameters(sel=faiss.IDSelectorBatch(ids))
        sims, near = self.faiss.search(vector.reshape(1, -1), min(20, len(ids)), params=only)
        asked = _words(query)
        by_words = {i: sum(self.weight[w] for w in asked & self.words[i]) for i in ids}
        exact = sorted((i for i in ids if by_words[i] > 0), key=lambda i: -by_words[i])[:20]

        # Two ranked lists, one by meaning and one by words. A row near the top of either list gets a high score.
        score = Counter()
        for ranked in (near[0].tolist(), exact):
            for place, i in enumerate(ranked):
                score[i] += 1 / (60 + place)
        return [self.rows[i] for i, _ in score.most_common(C.TOP_K)], float(sims[0][0])
