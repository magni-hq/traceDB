"""Offline hybrid retrieval over an immutable local snapshot."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import sqlite3

import numpy as np


def reviews():
    state = Path(os.getenv("MAGSYS_STATE") or Path.home()/".local/state/magsys")
    with sqlite3.connect((state/"campaigns.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        for seq, campaign, payload in db.execute(
                "SELECT seq,id,payload FROM events WHERE stage='review' ORDER BY seq"):
            data = json.loads(payload)
            if data.get("finding"):
                yield f"{campaign}#{seq}", data["finding"], data.get("next_test") or ""


def chunks(store, paths):
    from .index import chunks_of
    for path in paths:
        for offset, text, _, _ in chunks_of(path, store.read(path), 0):
            if text.strip():
                yield f"{path}@{offset}", text


def pack(x):
    blocks = x.reshape(len(x), -1, 32)
    scales = np.abs(blocks).max(axis=2) / 127
    q = np.rint(blocks / np.where(scales == 0, 1, scales)[:, :, None])
    return np.ascontiguousarray(q, dtype=np.int8), np.ascontiguousarray(scales, dtype=np.float16)


def build(root, rows):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    sources, texts = zip(*rows) if rows else ([], [])
    if len(texts) < 2:
        raise ValueError("need at least two documents")
    tf = TfidfVectorizer(dtype=np.float32, max_features=30000)
    matrix = tf.fit_transform(texts)
    svd = TruncatedSVD(n_components=min(96, max(1, len(texts)//2), matrix.shape[1]), random_state=42)
    svd.fit(matrix)
    basis = svd.components_.T * tf.idf_[:, None]
    basis = np.pad(basis, ((0, 0), (0, -basis.shape[1] % 32)))
    vectors = normalize(matrix @ (basis / tf.idf_[:, None]))
    q, scales = pack(vectors)
    root.mkdir(mode=0o700)
    with sqlite3.connect(root/"docs.db") as db:
        db.execute("CREATE VIRTUAL TABLE docs USING fts5(source UNINDEXED, body)")
        db.executemany("INSERT INTO docs VALUES (?,?)", zip(sources, texts))
    np.save(root/"codes.npy", q)
    np.save(root/"scales.npy", scales)
    np.save(root/"basis.npy", basis)
    (root/"terms.json").write_text(json.dumps(tf.get_feature_names_out().tolist()))
    (root/"ready").touch()
    return vectors


class Recall:
    def __init__(self, root):
        if not (root/"ready").exists():
            raise ValueError("missing or incomplete snapshot")
        self.db = sqlite3.connect((root/"docs.db").resolve().as_uri()+"?mode=ro", uri=True)
        self.q, self.scales, self.basis = (
            np.load(root/f"{name}.npy", mmap_mode="r") for name in ("codes", "scales", "basis"))
        self.words = {w: i for i, w in enumerate(json.loads((root/"terms.json").read_text()))}

        self.scan = None
        if lib := os.getenv("TRACEDB_RECALL_LIB"):
            self.scan = ctypes.CDLL(lib).scan_q8
            self.scan.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_size_t]*2
            self.scan.restype = None

    def encode(self, text):
        ids = [self.words[w] for w in re.findall(r"\b\w\w+\b", text.lower()) if w in self.words]
        return self.basis[ids].sum(axis=0) if ids else None

    def scores(self, x):
        if self.scan:
            x = np.ascontiguousarray(x, dtype=np.float32)
            rows, blocks, width = self.q.shape
            if (width != 32 or x.size != blocks*32 or self.scales.shape != (rows, blocks)
                    or self.q.dtype != np.int8 or self.scales.dtype != np.float16
                    or not self.q.flags.c_contiguous or not self.scales.flags.c_contiguous):
                raise ValueError("invalid Q8 layout")
            result = np.empty(rows, dtype=np.float32)
            self.scan(self.q.ctypes.data, self.scales.ctypes.data, x.ctypes.data,
                      result.ctypes.data, rows, blocks)
            return result
        dots = np.einsum("ijk,jk->ij", self.q, x.reshape(-1, 32))
        return (dots * self.scales).sum(axis=1)

    def lexical(self, text, k):
        terms = list(dict.fromkeys(re.findall(r"\w+", text)))[:64]
        if not terms:
            return []
        expr = " OR ".join(f'"{w}"' for w in terms)
        return [i-1 for i, in self.db.execute(
            "SELECT rowid FROM docs WHERE docs MATCH ? ORDER BY rank,rowid LIMIT ?", (expr, k))]

    def search(self, text, k=5):
        if k < 1:
            raise ValueError("limit must be positive")
        depth = max(k, 32)
        ranks = [self.lexical(text, depth)]
        x = self.encode(text)
        if x is not None:
            scores = self.scores(x)
            ranks.append([int(i) for i in np.argsort(-scores, kind="stable")[:depth] if scores[i] > 0])
        fused = {}
        for ranking in ranks:
            for pos, i in enumerate(ranking, 1):
                fused[i] = fused.get(i, 0) + 1/(60+pos)
        return [dict(id=i, source=s, text=t) for i in sorted(fused, key=fused.get, reverse=True)[:k]
                for s, t in self.db.execute("SELECT source,body FROM docs WHERE rowid=?", (i+1,))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    commands = p.add_subparsers(required=True, dest="action")
    commands.add_parser("magsys")
    store = commands.add_parser("store")
    store.add_argument("location")
    store.add_argument("paths", nargs="+")
    query = commands.add_parser("query")
    query.add_argument("text")
    query.add_argument("-k", type=int, default=5)
    a = p.parse_args()
    if a.action == "query":
        print(json.dumps(Recall(a.snapshot).search(a.text, a.k), indent=2))
        return
    if a.action == "store":
        from . import open_store
        rows = list(chunks(open_store(a.location), a.paths))
    else:
        rows = [(src, text) for src, text, _ in reviews()]
    build(a.snapshot, rows)
    print(f"Indexed {len(rows)} documents")


if __name__ == "__main__":
    main()
