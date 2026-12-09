"""A query-independent inverted index. Posting IDs follow corpus file order."""
from array import array
from collections import Counter, defaultdict
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / ".local/course/corpus"
INDEX = ROOT / ".local/bm25.sqlite"
TOKEN = re.compile("[a-z0-9]+")


def tokenize(text):
    return TOKEN.findall(text.lower())


def fingerprint():
    return hashlib.sha256((CORPUS / "documents.jsonl").read_bytes()).hexdigest()


def build():
    start = time.monotonic()
    postings = defaultdict(lambda: array("I"))
    documents = []
    with (CORPUS / "documents.jsonl").open(encoding="utf8") as manifest:
        for i, line in enumerate(manifest):
            row = json.loads(line)
            raw = (CORPUS / row["path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError(f"Corpus mismatch: {row['doc_id']}")
            words = tokenize(raw.decode("utf8"))
            documents.append((i, row["doc_id"], len(words)))
            for word, tf in Counter(words).items():
                postings[word].extend((i, tf))
    tmp = INDEX.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    with db:
        db.execute("CREATE TABLE meta (manifest TEXT, endian TEXT, tokenizer TEXT)")
        db.execute("INSERT INTO meta VALUES (?, ?, ?)", (fingerprint(), sys.byteorder, TOKEN.pattern))
        db.execute("CREATE TABLE docs (i INTEGER PRIMARY KEY, id TEXT UNIQUE, length INTEGER)")
        db.executemany("INSERT INTO docs VALUES (?, ?, ?)", documents)
        db.execute("CREATE TABLE terms (word TEXT PRIMARY KEY, postings BLOB) WITHOUT ROWID")
        db.executemany("INSERT INTO terms VALUES (?, ?)", ((w, postings[w]) for w in sorted(postings)))
    db.close()
    os.replace(tmp, INDEX)
    print(json.dumps(dict(documents=len(documents), terms=len(postings),
                          seconds=round(time.monotonic()-start, 2), bytes=INDEX.stat().st_size)))


def search(question, limit=100, k1=1.2, b=0.75):
    db = sqlite3.connect(INDEX.as_uri() + "?mode=ro", uri=True)
    try:
        if db.execute("SELECT * FROM meta").fetchone() != (fingerprint(), sys.byteorder, TOKEN.pattern):
            raise ValueError("Rebuild the index for this corpus and machine")
        ids, lengths = zip(*db.execute("SELECT id,length FROM docs ORDER BY i"))
        n = len(ids)
        avg = sum(lengths) / n
        norm = [k1 * (1-b+b*dl/avg) for dl in lengths]
        scores = [0.0] * n
        weights = {}
        for word in sorted(set(tokenize(question))):
            row = db.execute("SELECT postings FROM terms WHERE word=?", (word,)).fetchone()
            if not row:
                continue
            values = memoryview(row[0]).cast("I")
            df = len(values) // 2
            weights[word] = math.log(1 + (n-df+0.5)/(df+0.5))
            for i, tf in zip(values[::2], values[1::2]):
                scores[i] += weights[word]*tf*(k1+1)/(tf+norm[i])
        top = heapq.nlargest(limit, range(n), key=scores.__getitem__)
        return [{"doc_id": ids[i], "score": scores[i]} for i in top if scores[i] > 0], weights
    finally:
        db.close()


if __name__ == "__main__":
    build()
