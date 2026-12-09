"""Passage BM25 with sparse postings and exact per-document maxima."""
from array import array
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
import sqlite3
import time

import numpy as np
from .index import ROOT, CORPUS, tokenize
from .passages import PATH

DB = ROOT / ".local/passages.sqlite"


def digest():
    return hashlib.sha256(PATH.read_bytes()).hexdigest()


def build():
    t0 = time.monotonic()
    postings = defaultdict(lambda: array("I"))
    docs, lengths, offsets = [], [], []
    current = None
    with PATH.open() as rows:
        for i, line in enumerate(rows):
            doc, start, end = json.loads(line)
            if doc != current:
                current = doc
                text = (CORPUS / "docs" / (doc + ".txt")).read_text(encoding="utf8")
                docs.append(doc)
            terms = tokenize(text[start:end])
            lengths.append(len(terms))
            offsets.append((len(docs)-1, start, end))
            for term, count in Counter(terms).items():
                postings[term].extend((i, count))
    tmp = DB.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    with db:
        db.execute("CREATE TABLE meta (signature TEXT, docs TEXT, spans BLOB, lengths BLOB)")
        db.execute("INSERT INTO meta VALUES (?,?,?,?)",
                   (digest(), json.dumps(docs), np.array(offsets, dtype='<i4'), np.array(lengths, dtype='<i4')))
        db.execute("CREATE TABLE terms (word TEXT PRIMARY KEY, data BLOB) WITHOUT ROWID")
        db.executemany("INSERT INTO terms VALUES (?,?)",
                       ((w, np.asarray(postings[w], dtype='<u4')) for w in sorted(postings)))
    db.close()
    os.replace(tmp, DB)
    print(json.dumps(dict(documents=len(docs), passages=len(lengths), terms=len(postings),
                          bytes=DB.stat().st_size, seconds=time.monotonic()-t0)))


class Sparse:
    def __init__(self):
        self.db = sqlite3.connect(DB.as_uri()+"?mode=ro", uri=True)
        signature, docs, offsets, lengths = self.db.execute("SELECT * FROM meta").fetchone()
        if signature != digest():
            raise ValueError("Passage mapping has changed. Rebuild src.sparse")
        self.docs = json.loads(docs)
        self.spans = np.frombuffer(offsets, dtype='<i4').reshape(-1, 3)
        self.first = np.flatnonzero(np.r_[True, np.diff(self.spans[:, 0]) != 0])
        self.ends = np.r_[self.first[1:], len(self.spans)]
        self.by_doc = {doc: slice(a,b) for doc,a,b in zip(self.docs, self.first, self.ends)}
        lengths = np.frombuffer(lengths, dtype='<i4').astype('f')
        self.norm = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())

    def scores(self, query):
        scores = np.zeros(len(self.spans), dtype='f')
        for word in sorted(set(tokenize(query))):
            row = self.db.execute("SELECT data FROM terms WHERE word=?", (word,)).fetchone()
            if row is None:
                continue
            idx, count = np.frombuffer(row[0], dtype='<u4').reshape(-1, 2).T
            df = len(idx)
            if df > .15*len(scores):
                continue
            idf = math.log((len(scores)+1)/(df+.5))
            scores[idx] += idf * 2.2 * count / (count + self.norm[idx])
        return scores

    def best(self, scores, limit=100):
        maxima = np.maximum.reduceat(scores, self.first)
        order = np.argsort(-maxima, kind="stable")[:limit]
        return [{"doc_id": self.docs[i], "score": float(maxima[i])}
                for i in order if maxima[i] > 0]

    def windows(self, scores, doc, k=2):
        sl = self.by_doc[doc]
        indices = np.argsort(-scores[sl], kind="stable")[:k] + sl.start
        return [(int(self.spans[i,1]), int(self.spans[i,2]), float(scores[i])) for i in indices]


if __name__ == "__main__":
    build()
