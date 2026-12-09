"""Composable document ranking stages. None of these modules has label access."""
from collections import defaultdict
import re
import time

from .index import search, tokenize
from .sparse import Sparse


def clauses(query):
    """Split only at syntactic boundaries. Keep short fragments with a neighbor."""
    parts = re.split(r"(?<=[.?!;])\s+|,\s+(?=(?:who|which|where|and|but|that|in)\b)", query, flags=re.I)
    groups = []
    for part in parts:
        if not part.strip():
            continue
        if groups and (len(tokenize(part)) < 6 or len(tokenize(groups[-1])) < 6):
            groups[-1] += " " + part
        else:
            groups.append(part.strip())
    while len(groups) > 4:
        i = min(range(len(groups)-1), key=lambda j: len(groups[j])+len(groups[j+1]))
        groups[i:i+2] = [" ".join(groups[i:i+2])]
    distinct = list(dict.fromkeys(groups))
    return distinct if len(distinct) > 1 else []


def prior(hits, k=60):
    return {hit["doc_id"]: (k+1)/(k+i) for i,hit in enumerate(hits, 1)}


def ordered(scores, limit=100):
    return [{"doc_id": d, "score": float(scores[d])}
            for d in sorted(scores, key=lambda d: (-scores[d], d))[:limit]]


def fuse(routes, limit=100, k=60):
    scores = defaultdict(float)
    for weight, hits in routes:
        for d, p in prior(hits,k).items():
            scores[d] += weight * p
    return ordered(scores, limit)


def ids(hits):
    return [h["doc_id"] for h in hits]


class Ranker:
    def __init__(self, variant):
        self.variant = variant
        self.sparse = Sparse()
        self.dense = self.cross = None
        if variant in ("p3", "q3", "r2", "r3", "r4"):
            from .dense import Dense
            self.dense = Dense()
        if variant in ("r1", "r2", "r3"):
            from .dense import Reranker
            self.cross = Reranker()

    def rank(self, query, log):
        t = time.monotonic()
        whole, _ = search(query)
        log.stage("full_bm25", {"query":query}, {"hits":whole}, ids(whole), t)
        t = time.monotonic()
        sparse = self.sparse
        scores = sparse.scores(query)
        passages = sparse.best(scores)
        log.stage("passage_bm25", {"query":query}, {"hits":passages}, ids(passages), t)
        routes = [(1.,whole), (1.,passages)]
        components = []
        if self.variant in ("p1", "p2", "p3"):
            routes = [(1., passages)]
        if self.variant not in ("r0", "q1", "r1", "p1"):
            queries = clauses(query)
            for part in queries:
                t = time.monotonic()
                hits = sparse.best(sparse.scores(part))
                log.stage("clause_bm25", {"query":part}, {"hits":hits}, ids(hits), t)
                components.append(prior(hits))
                routes.append(((.5 if self.variant in ("p2","p3") else 1.)/len(queries), hits))
        dense_spans = {}
        if self.dense:
            t = time.monotonic()
            semantic = self.dense.search(query, limit=100)
            log.encoder(self.dense)
            log.stage("bge", {"query":query}, {"hits":semantic}, ids(semantic), t)
            dense_spans = {hit["doc_id"]:(hit["start"],hit["end"]) for hit in semantic}
            routes.append((.5 if self.variant=="p3" else 1.,semantic))
        t = time.monotonic()
        k = 3 if self.variant=="p3" else 60
        pool = whole if self.variant in ("r0","r1") else fuse(routes, k=k)
        log.stage("candidates", {"variant":self.variant, "k":k}, {"hits":pool}, ids(pool), t)
        top = pool[:50]
        base = prior(top)
        spans = {}
        t = time.monotonic()
        for d in ids(top):
            pieces = [(a,b) for a,b,_ in sparse.windows(scores,d)]
            if d in dense_spans and dense_spans[d] not in pieces:
                pieces = [pieces[0], dense_spans[d]]
            spans[d] = pieces
        if self.cross:
            pairs = [(d, a, b) for d in ids(top) for a,b in spans[d]]
            texts = {d:log.text(d) for d in ids(top)}
            values = self.cross.score(query, [texts[d][a:b] for d,a,b in pairs])
            if len(values) != len(pairs):
                raise ValueError("Cross-encoder score count mismatch")
            log.encoder(self.cross)
            best = {}
            for (d,a,b),value in zip(pairs,values):
                if d not in best or value>best[d]:
                    best[d] = float(value)
                    spans[d] = [(a,b)] + [p for p in spans[d] if p!=(a,b)]
            cross = ordered(best)
            log.stage("cross_encoder", {"query":query, "pairs":len(pairs)},
                      {"hits":cross, "ranges":spans}, ids(cross), t)
            rel = prior(cross)
            base = {d:.4*base[d] + .6*rel[d] for d in base}
        t = time.monotonic()
        if self.variant in ("r3","r4") and components:
            base = {d:.8*base[d]+.2*sum(c.get(d,0) for c in components)/len(components) for d in base}
        ranked = ordered(base,10)
        log.stage("final_ranking", {"variant":self.variant}, {"hits":ranked}, ids(ranked), t)
        return ids(ranked), spans, scores

    def evidence(self, docs, spans, scores, log):
        t = time.monotonic()
        chosen = []
        for d in docs:
            if d in spans:
                a,b = spans[d][0]
            else:
                a,b,_ = self.sparse.windows(scores,d,1)[0]
            text = log.text(d)[a:b]
            if len(text)>=20:
                chosen.append({"doc_id":d,"start":a,"text":text})
            if len(chosen)==5:
                break
        log.stage("evidence", {"limit":5}, {"spans":chosen}, ids(chosen), t)
        return [{"doc_id":s["doc_id"],"text":s["text"]} for s in chosen]
