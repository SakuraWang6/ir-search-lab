"""Train-only tuning of one-hop semantic and lexical entity retrieval.

At inference a question first yields two matrices from ClueIndex and EntityRank.
The graph, site counts and every other prior come exclusively from the corpus.
"""
from itertools import product
import json
import time
from urllib.parse import urlsplit

import numpy as np

from experiments.clues import CACHE, rows
from experiments.entity_rank import EntityRank, evaluate, records
from experiments.entity_walk import EntityWalk
from src.index import CORPUS, ROOT


def relative(a):
    return a / np.maximum(1e-8, a.max(axis=-1, keepdims=True))


def positive(a):
    return relative(np.maximum(a-a.mean(axis=-1, keepdims=True), 0))


def ordered_pool(values, k=200):
    """Vectorized stable top k. Only equal-boundary rows need a full sort."""
    k = min(k, values.shape[-1])
    idx = np.argpartition(-values, k-1, axis=-1)[:, :k]
    idx.sort(axis=-1)
    raw = np.take_along_axis(values, idx, axis=-1)
    order = np.argsort(-raw, axis=-1, kind="stable")
    idx = np.take_along_axis(idx, order, axis=-1)
    threshold = raw.min(axis=-1, keepdims=True)
    ties = (values == threshold).sum(axis=1) > (raw == threshold).sum(axis=1)
    for i in np.flatnonzero(ties):
        idx[i] = np.argsort(-values[i], kind="stable")[:k]
    return idx


def site_repeats(hosts):
    """Mark later hits from the same site, preserving the first."""
    group = np.argsort(hosts, axis=1, kind="stable")
    ordered = np.take_along_axis(hosts, group, axis=1)
    repeated = np.zeros_like(hosts, dtype=bool)
    np.put_along_axis(repeated, group[:,1:], ordered[:,1:] == ordered[:,:-1], axis=1)
    return repeated


class TunedEntity:
    def __init__(self, rank):
        self.rank = rank
        self.walk = EntityWalk(rank)
        hosts = [urlsplit(x["url"]).hostname or "" for x in records(CORPUS/"documents.jsonl")]
        self.host = np.unique(hosts, return_inverse=True)[1]

    def seeds(self, x, entity, clause, length, site):
        p, c, t, g = np.moveaxis(entity, 1, 0)
        semantic = (positive(x[:,:,12]) + clause*positive(x[:,:,21])) * (1.5/(1+clause))
        seed = p + .3*c + .1*t + .6*g + semantic
        prior = np.exp(-length*self.rank.size - site*self.rank.source + .14*self.walk.degree)
        current = seed*prior
        selected = np.maximum(0, current - np.partition(current, -200, axis=1)[:,[-200]])
        forward = relative((self.walk.reverse @ selected.T).T)
        backward = relative((self.walk.graph @ selected.T).T)
        return seed, prior, forward, backward

    def pool(self, state, reverse, gain):
        seed, prior, forward, backward = state
        support = relative(forward + reverse*backward)
        full = (seed + gain*seed.max(axis=1, keepdims=True)*support)*prior
        top = ordered_pool(full)
        values = np.take_along_axis(full, top, axis=1)
        repeated = site_repeats(self.host[top])
        return top, values, repeated

    def diversify(self, pool, discount, limit=10):
        top, values, repeated = pool
        score = values * (1-discount*repeated)
        order = np.argsort(-score, axis=1, kind="stable")[:, :limit]
        return np.take_along_axis(top, order, axis=1), np.take_along_axis(score, order, axis=1)

    def rank_features(self, x, entity, config, limit=10):
        state = self.seeds(x[None], entity[None], *config[:3])
        pool = self.pool(state, *config[3:5])
        idx, values = self.diversify(pool, config[5], limit)
        return [{"doc_id": self.rank.docs[i], "score": float(v)} for i,v in zip(idx[0],values[0])]


def load(rank, split):
    questions = rows(split)
    path = ROOT/f".local/entity_{split}.npy"
    keys = json.loads(path.with_suffix(".json").read_text())
    if keys != {"questions":[q["id"] for q in questions], "docs":rank.docs}:
        raise ValueError("Stale cache order")
    x = np.stack([np.load(CACHE/f"{split}_{q['id']}.npy") for q in questions])
    return questions, x, np.load(path)


def run():
    start = time.monotonic()
    rank = EntityRank()
    model = TunedEntity(rank)
    docs = np.asarray(rank.docs)
    train, x, entity = load(rank, "train")
    labels = records(CORPUS.parent/"datas/train_labels.jsonl")
    table = []
    for seed_params in product((.5, 1.5, 4.), (.08, .15, .21), (.04, .08)):
        state = model.seeds(x, entity, *seed_params)
        for reverse, gain in product((.5, 1., 2.), (.35, .55, .8, 1.1)):
            pool = model.pool(state, reverse, gain)
            for penalty in (0, .10, .3):
                idx, _ = model.diversify(pool, penalty)
                pred = {q["id"]: d.tolist() for q,d in zip(train, docs[idx], strict=True)}
                hit, recall = evaluate(pred, labels)
                table.append(dict(config=(*seed_params,reverse,gain,penalty), hit=hit, recall=recall))
    chosen = max(table, key=lambda d: (d["hit"], d["recall"]))
    print("train", chosen, flush=True)
    dev, x, entity = load(rank, "dev")
    pred = {}
    for q, clues, features in zip(dev, x, entity, strict=True):
        hits = model.rank_features(clues, features, chosen["config"])
        pred[q["id"]] = [h["doc_id"] for h in hits]
    metrics = evaluate(pred, records(CORPUS.parent/"datas/dev_labels.jsonl"))
    print("dev", metrics, flush=True)
    result = dict(train=chosen, grid=table, dev=metrics, predictions=pred, seconds=time.monotonic()-start)
    (ROOT/"output/entity_tune.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
