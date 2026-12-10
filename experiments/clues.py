"""Question-only retrieval features. No document IDs, query IDs or labels as features."""
import json
import re
from pathlib import Path

import numpy as np

from src.index import ROOT, CORPUS
from src.sparse import Sparse

DATA = ROOT / '.local/course/datas'
CACHE = ROOT / '.local/clues_v1'


def parts(query):
    sentences = re.split(r'(?<=[.?!;])\s+|\s+[-•]\s+|\s+\d[.)]\s+|,\s+(?=(?:who|which|where|and|but|that|in|another)\b)', query, flags=re.I)
    chunks = []
    for s in sentences:
        if not s.strip():
            continue
        if chunks and (len(s.split()) < 6 or len(chunks[-1].split()) < 6):
            chunks[-1] += ' ' + s
        else:
            chunks.append(s.strip())
    while len(chunks) > 9:
        i = min(range(len(chunks)-1), key=lambda j: len(chunks[j])+len(chunks[j+1]))
        chunks[i:i+2] = [' '.join(chunks[i:i+2])]
    return [query] + (chunks if len(chunks)>1 else [])


def ranks(s):
    order = np.argsort(-s, kind='stable')
    r = np.empty_like(order)
    r[order] = np.arange(1, len(s)+1)
    return np.where(s > 0, r, len(s)+1)


def views(scores):
    sub = scores[1:] if len(scores)>1 else scores
    rank = np.stack([ranks(s) for s in sub])
    maximum = np.maximum(scores.max(axis=1, keepdims=True), 1e-6)
    normalized = scores / maximum
    z = (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True)+1e-6)
    return np.stack([scores[0], ranks(scores[0]), normalized[0], z[0], rank.min(0),
                     (1/(rank+5)).mean(0), (1/(rank+60)).mean(0), sub.mean(0),
                     normalized[1:].max(0) if len(scores)>1 else normalized[0],
                     z[1:].max(0) if len(scores)>1 else z[0], rank[0], rank[-1]])


class ClueIndex:
    def __init__(self):
        from src.dense import Dense
        self.sparse = Sparse()
        self.dense = Dense()
        if list(self.sparse.docs) != [self.dense.rows[i][0] for i in self.sparse.first]:
            raise ValueError('Passage alignment mismatch')

    def retrieve(self, query):
        import mlx.core as mx
        from src.dense import PREFIX
        p = parts(query)
        vec = self.dense.encoder.encode([PREFIX+s for s in p])
        sim = np.asarray(mx.array(vec) @ self.dense.vectors.T)
        semantic = np.maximum.reduceat(sim, self.sparse.first, axis=1)
        lexical = np.stack([np.maximum.reduceat(self.sparse.scores(s), self.sparse.first) for s in p])
        return np.concatenate([views(lexical), views(semantic)]).T.astype('f'), self.dense.encoder.last_tokens


def rows(split):
    if split not in ('train', 'dev'):
        raise ValueError('Development experiment only')
    return list(map(json.loads, (DATA/f'{split}.jsonl').read_text().splitlines()))


if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True)
    index = ClueIndex()
    for split in ('train', 'dev'):
        for i, row in enumerate(rows(split), 1):
            path = CACHE / f"{split}_{row['id']}.npy"
            if not path.exists():
                x, _ = index.retrieve(row['question'])
                np.save(path, x)
            if i % 10 == 0:
                print(split, i, flush=True)
