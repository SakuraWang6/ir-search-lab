"""Two steps of query-seeded, bidirectional entity propagation.

The graph is independent of all questions. For standalone diagnostics, run
experiments.clues and experiments.entity_rank first to produce feature caches.
"""
import json
import numpy as np
from scipy.sparse import csr_matrix

from experiments.clues import CACHE, rows
from experiments.entity_rank import EntityRank, evaluate, records, relative
from src.index import CORPUS, ROOT


def normalize(values):
    return (values-values.mean()) / max(float(values.std()), 1e-8)


class EntityWalk:
    def __init__(self, rank):
        n = len(rank.docs)
        self.graph = csr_matrix((rank.edge, (rank.src, rank.dst)), shape=(n,n))
        self.reverse = self.graph.T.tocsr()
        self.degree = normalize(np.log1p(np.asarray(self.graph.sum(axis=0)).ravel()))
        self.prior = np.exp(-.15*rank.size - .08*rank.source + .14*self.degree)

    def features(self, x, entity):
        p, c, t, g = entity
        semantic = relative(np.maximum(normalize(x[:,12]), 0))
        parts = relative(np.maximum(normalize(x[:,21]), 0))
        seed = p + .3*c + .1*t + .6*g + semantic + .5*parts
        current = seed * self.prior
        result = [self.degree, self.prior, current]
        for _ in range(2):
            selected = np.maximum(0, current - np.partition(current, -200)[-200])
            forward = relative(self.reverse @ selected)
            backward = relative(self.graph @ selected)
            support = relative(forward + backward)
            current = (seed + .8*seed.max()*support) * self.prior
            result.extend([forward, backward, current])
        return np.stack(result)


def run():
    rank = EntityRank()
    walk = EntityWalk(rank)
    result = {}
    for split in ("train", "dev"):
        questions = rows(split)
        path = ROOT/f".local/entity_{split}.npy"
        keys = json.loads(path.with_suffix(".json").read_text())
        if keys != {"questions": [q["id"] for q in questions], "docs": rank.docs}:
            raise ValueError("Invalid entity feature order")
        predictions = [{} for _ in range(3)]
        for q, entity in zip(questions, np.load(path), strict=True):
            x = np.load(CACHE/f"{split}_{q['id']}.npy")
            features = walk.features(x, entity)
            for ranking, values in zip(predictions, features[2::3], strict=True):
                order = np.argsort(-values,kind="stable")[:10]
                ranking[q["id"]] = [rank.docs[i] for i in order]
        labels = records(CORPUS.parent/f"datas/{split}_labels.jsonl")
        result[split] = [evaluate(pred, labels) for pred in predictions]
        print(split, result[split])
    result["dev_predictions"] = predictions[-1]
    (ROOT/"output/entity_walk.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
