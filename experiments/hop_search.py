"""Corpus-only iterative retrieval from bridge terms in evidence windows.

Input is a question and an ordered list of seed IDs. Each hop searches the
entire passage index. The originating document cannot support itself. The
diagnostic entry point scores only out-of-fold training seeds.
"""
from collections import Counter
from functools import lru_cache
import json
import math
import re
import sqlite3

import numpy as np

from src.index import ROOT, INDEX, CORPUS, tokenize
from src.sparse import Sparse


def terms(text, excerpt, excluded):
    """Prefer proper names and title words, then repeated distinctive terms."""
    title = re.search(r'(?m)^title: (.+)$', text[:600])
    title_words = set(tokenize(title[1] if title else text[:100]))
    names = [s.lower() for s in re.findall(r'\b[A-Z][A-Za-z]{2,}\b', excerpt)]
    counts = Counter(tokenize(excerpt))
    result = {}
    for w in sorted((title_words | set(names) | {w for w,c in counts.items() if c>1}) - excluded):
        if not w.isalpha() or len(w)<3:
            continue
        result[w] = (1.4*(w in title_words) + (w in names) + .3*min(4,counts[w]))
    return result


def relative(a):
    return a / max(float(a.max()), 1e-8)


def order(a,k):
    top = np.argsort(-a,kind='stable')[:k]
    return top[a[top]>0]


class HopSearch:
    def __init__(self):
        self.sparse = Sparse()
        self.docs = self.sparse.docs
        self.index = {d:i for i,d in enumerate(self.docs)}
        self.db = sqlite3.connect(INDEX.as_uri()+'?mode=ro',uri=True)
        if [d[0] for d in self.db.execute('SELECT id FROM docs ORDER BY i')] != self.docs:
            raise ValueError('Document and passage index order differ')
        self.history = []

    @lru_cache(maxsize=50000)
    def df(self, term):
        row = self.db.execute('SELECT length(postings) FROM terms WHERE word=?',(term,)).fetchone()
        return row[0]//8 if row else 0

    def extract(self, doc, scores, excluded):
        text = (CORPUS/'docs'/(doc+'.txt')).read_text()
        excerpt = '\n'.join(text[a:b] for a,b,_ in self.sparse.windows(scores,doc,2))
        candidates = terms(text,excerpt,excluded)
        n = len(self.docs)
        weighted = {w:v*math.log(n/self.df(w)) for w,v in candidates.items() if 2<=self.df(w)<=150}
        best = sorted(weighted,key=lambda w:(-weighted[w],w))[:12]
        return {w:weighted[w] for w in best}

    def expand(self, seed, scores, excluded):
        """Collect sparse matches for each source separately to remove self edges."""
        result = np.zeros_like(scores)
        documents = np.zeros(len(self.docs),dtype='f')
        bridges = {}
        for rank,doc in enumerate(seed):
            words = self.extract(doc,scores,excluded)
            if not words:
                continue
            bridges[doc] = list(words)
            indices,values = [],[]
            for word,weight in words.items():
                row = self.sparse.db.execute('SELECT data FROM terms WHERE word=?',(word,)).fetchone()
                if row is None:
                    continue
                idx,tf = np.frombuffer(row[0],dtype='<u4').reshape(-1,2).T
                away = self.sparse.spans[idx,0]!=self.index[doc]
                idx,tf = idx[away],tf[away]
                indices.append(idx)
                values.append(weight*tf/(tf+self.sparse.norm[idx]))
            if not indices:
                continue
            idx,inverse = np.unique(np.concatenate(indices),return_inverse=True)
            if not len(idx):
                continue
            weight = np.bincount(inverse,weights=np.concatenate(values))
            # A strong bridge co-occurs with original clues in the same passage.
            match = relative(weight)*(.35+scores[idx])/(1+rank*.15)
            result[idx] += match
            support = np.zeros_like(documents)
            np.maximum.at(support,self.sparse.spans[idx,0],match)
            documents += support
        return result,documents,bridges

    def search(self,question,seed_ids):
        self.history = []
        seed_ids = list(dict.fromkeys(seed_ids))
        if not set(seed_ids).issubset(self.index):
            raise ValueError('Unknown seed')
        scores = relative(self.sparse.scores(question))
        original = np.maximum.reduceat(scores,self.sparse.first)
        if not seed_ids:
            seed_ids = [self.docs[i] for i in order(original,100)]
        seed = seed_ids[:10]
        seed_prior = np.zeros(len(self.docs))
        for i,d in enumerate(seed_ids):
            seed_prior[self.index[d]] = 1/(1+i/8)
        used = set()
        excluded = set(tokenize(question))
        feedback = np.zeros_like(original)
        read_scores = scores
        for hop in range(2):
            if not seed:
                break
            used.update(seed)
            passage,docs,bridges = self.expand(seed,read_scores,excluded)
            if not bridges:
                break
            excluded.update(w for terms_ in bridges.values() for w in terms_)
            best = np.maximum.reduceat(passage,self.sparse.first)
            signal = relative(docs + best)
            feedback += signal*(.5**hop)
            candidate = signal*(.5+original+.35*seed_prior)
            ranked = [self.docs[i] for i in order(candidate,100)]
            seed = [d for d in ranked if d not in used][:8]
            self.history.append(dict(bridges=bridges,hits=ranked))
            read_scores = .65*scores+.35*relative(passage)
        self.feedback = feedback
        self.scores = seed_prior+.25*original+.5*feedback
        return [self.docs[i] for i in order(self.scores,100)]


def train():
    folder = ROOT/'output/v3'
    data = ROOT/'.local/course/datas'
    seeds = json.loads((folder/'train_base.json').read_text())
    engine = HopSearch()
    runs = {}
    for line in (data/'train.jsonl').read_text().splitlines():
        row = json.loads(line)
        q = row['id']
        result = engine.search(row['question'],seeds[q])
        runs[q] = dict(docs=result,feedback=[engine.docs[j] for j in order(engine.feedback,100)],
                       history=engine.history)
    if len(runs)!=100 or runs.keys()!=seeds.keys():
        raise ValueError('Incomplete training anchors')
    (folder/'train_hop.json').write_text(json.dumps(runs))
    truth = {r['id']:r for r in map(json.loads,(data/'train_labels.jsonl').read_text().splitlines())}
    for key,run in [('base',seeds),('hop',{i:r['docs'] for i,r in runs.items()}),
                   ('feedback',{i:r['feedback'] for i,r in runs.items()}),
                   ('union',{i:seeds[i]+r['feedback'] for i,r in runs.items()})]:
        def hits(k):
            return sum(bool(set(doc[:k])&set(truth[i]['gold_doc_ids'])) for i,doc in run.items())
        print(key,[hits(k) for k in (1,5,10,50,100,200)])
    # Fixed-quota diagnostics on train only, after all prediction files exist.
    for depth in (0,1):
        for quota in range(6):
            hits = added = lost = 0
            recall = 0.
            for i,base in seeds.items():
                history = runs[i]['history']
                expansion = history[depth]['hits'] if depth < len(history) else []
                docs = set(list(dict.fromkeys(base[:10-quota]+expansion[:quota]+base))[:10])
                goal = set(truth[i]['gold_doc_ids'])
                ev = set(truth[i]['evidence_doc_ids'])
                before,after = bool(goal & set(base[:10])),bool(goal & docs)
                hits += after
                added += after and not before
                lost += before and not after
                recall += len(docs & ev)/len(ev)
            print(dict(hop=depth+1,quota=quota,hits=hits,added=added,lost=lost,
                       recall=recall/len(seeds)))


if __name__ == '__main__':
    train()
