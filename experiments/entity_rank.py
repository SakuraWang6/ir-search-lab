"""CPU-only lexical retrieval and title-to-body entity propagation.

Run with python -m experiments.entity_rank. The ranker only reads the corpus
and indices. The offline driver selects a configuration on train, then scores
dev with the selected parameters. These are retrieval diagnostics, not a run.
"""
from collections import Counter, defaultdict
from itertools import product
import json
import re
import sqlite3
import time
from urllib.parse import urlsplit

import numpy as np

from src.index import CORPUS, INDEX, ROOT, tokenize
from src.ranking import clauses
from src.sparse import Sparse


def records(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def title_terms(text):
    title = re.search(r"^title: (.+)$", text, flags=re.M)
    words = tokenize(title[1] if title else text[:130])
    names = re.findall(r"\b[A-Z][a-z]{3,}\b", text[:750])
    return set(words + [x.lower() for x in names]) - {"wikipedia", "published", "author"}


def relative(scores):
    return scores / max(1e-8, float(scores.max()))


class EntityRank:
    def __init__(self):
        self.sparse = Sparse()
        rows = records(CORPUS / "documents.jsonl")
        self.docs = [x["doc_id"] for x in rows]
        if self.docs != self.sparse.docs:
            raise ValueError("Index ordering mismatch")
        hosts = [urlsplit(x["url"]).hostname or "" for x in rows]
        frequency = Counter(hosts)
        self.wiki = np.array(["wikipedia.org" in h for h in hosts], dtype=float)
        self.size = np.log(np.clip([x["chars"]/10000 for x in rows], .2, 20))
        self.source = np.log([frequency[h] for h in hosts]) * (1-self.wiki)
        # Link each document to other documents mentioning its rare names.
        title_docs = defaultdict(list)
        for i, row in enumerate(rows):
            with (CORPUS / row["path"]).open() as f:
                for word in title_terms(f.read(800)):
                    if len(word) >= 4 and not word.isnumeric():
                        title_docs[word].append(i)
        self.title_docs = title_docs
        n = len(rows)
        graph = defaultdict(float)
        with sqlite3.connect(INDEX.as_uri()+"?mode=ro", uri=True) as db:
            if [r[0] for r in db.execute("SELECT id FROM docs ORDER BY i")] != self.docs:
                raise ValueError("Full document ordering mismatch")
            for word, targets in sorted(title_docs.items()):
                row = db.execute("SELECT postings FROM terms WHERE word=?", (word,)).fetchone()
                if not row:
                    continue
                pairs = np.frombuffer(row[0], dtype=np.uint32).reshape(-1,2)
                if not 2 <= len(pairs) <= 100:
                    continue
                weight = np.log(n/len(pairs)) ** 2
                for source, count in pairs.tolist():
                    for target in targets:
                        if source != target:
                            graph[source,target] += weight * min(count, 3)
        self.src, self.dst = np.array(list(graph), dtype=np.int32).T
        self.edge = np.fromiter(graph.values(), dtype=float)
        self.edge /= np.sqrt(np.bincount(self.src, weights=self.edge**2)[self.src])
        self.edge /= np.sqrt(np.bincount(self.dst, weights=self.edge)[self.dst])

    def features(self, question):
        sparse = self.sparse
        def maxima(q):
            return relative(np.maximum.reduceat(sparse.scores(q), sparse.first))
        passage = maxima(question)
        parts = clauses(question)
        pieces = np.max([maxima(q) for q in parts], axis=0) if parts else passage
        title = np.zeros(len(passage))
        for word in sorted(set(tokenize(question))):
            docs = self.title_docs.get(word)
            if docs and len(docs) < 1000:
                title[docs] += np.log(len(passage)/len(docs))
        seed = np.maximum(passage, pieces * .85)
        cutoff = np.partition(seed, -100)[-100]
        propagation = np.bincount(self.dst, weights=self.edge * np.maximum(
            seed[self.src] - cutoff, 0), minlength=len(seed))
        return np.stack([passage, pieces, relative(title), relative(propagation)])

    def score(self, features, config):
        p, c, t, g = features
        clause, title, graph, size, host, wiki = config
        return (p + clause*c + title*t + graph*g) * np.exp(
            -size*self.size - host*self.source + wiki*self.wiki)

    def rank(self, question, config, limit=10):
        scores = self.score(self.features(question), config)
        return [self.docs[i] for i in np.argsort(-scores, kind="stable")[:limit]]


def measure(rank, rows, features, config):
    predictions = {}
    for row, data in zip(rows, features):
        scores = rank.score(data, config)
        top = np.argpartition(-scores, 10)[:10]
        predictions[row["id"]] = [rank.docs[i] for i in top[np.argsort(-scores[top])]]
    return predictions


def evaluate(predictions, labels):
    if set(predictions) != {row["id"] for row in labels}:
        raise ValueError("Incomplete predictions")
    hits = 0
    ev = 0.
    for row in labels:
        docs = set(predictions[row["id"]])
        hits += bool(docs.intersection(row["gold_doc_ids"]))
        ev += len(docs.intersection(row["evidence_doc_ids"])) / len(row["evidence_doc_ids"])
    return hits, ev/len(labels)


def run():
    start = time.monotonic()
    rank = EntityRank()
    print("index", time.monotonic()-start, "edges", len(rank.edge), flush=True)
    data = CORPUS.parent/"datas"
    train = records(data/"train.jsonl")
    features = [rank.features(q["question"]) for q in train]
    np.save(ROOT/".local/entity_train.npy", np.array(features))
    print("train features", time.monotonic()-start, flush=True)
    labels = records(data/"train_labels.jsonl")
    grid = product((0, .3, .8), (0, .1), (0, .25, .6), (0, .05, .1),
                   (0, .05, .1), (0, .2, .4))
    table = []
    for config in grid:
        metrics = evaluate(measure(rank, train, features, config), labels)
        table.append((metrics, config))
    metrics, config = max(table, key=lambda r: r[0])
    print("train", metrics, config, "plain", table[0], flush=True)
    dev = records(data/"dev.jsonl")
    features = [rank.features(q["question"]) for q in dev]
    np.save(ROOT/".local/entity_dev.npy", np.array(features))
    predictions = measure(rank, dev, features, config)
    dev_metrics = evaluate(predictions, records(data/"dev_labels.jsonl"))
    result = dict(config=config, train=metrics, train_grid=table, dev=dev_metrics,
                  predictions=predictions, seconds=time.monotonic()-start)
    (ROOT/"output/entity_rank.json").write_text(json.dumps(result, indent=2))
    print("dev", dev_metrics, "seconds", result["seconds"])


if __name__ == "__main__":
    run()
