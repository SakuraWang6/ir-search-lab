"""Train-only supervised reranking with held-out queries and graph propagation."""
from collections import Counter
import json
from urllib.parse import urlsplit

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold

from experiments.clues import CACHE, DATA, rows, ranks
from experiments.links import GRAPH
from src.index import ROOT, CORPUS


class Features:
    def __init__(self):
        corpus = list(map(json.loads, (CORPUS/'documents.jsonl').read_text().splitlines()))
        self.docs = np.array([d['doc_id'] for d in corpus])
        g = np.load(GRAPH)
        assert np.array_equal(g['docs'], self.docs)
        self.links, self.sim = g['links'], g['sim']
        host = [urlsplit(d['url']).hostname or '' for d in corpus]
        counts = Counter(host)
        wiki = np.array(['wikipedia.org' in h for h in host], dtype=float)
        self.size = np.log(np.clip([x['chars']/10000 for x in corpus], .2, 20))
        self.source = np.log([counts[h] for h in host]) * (1-wiki)
        self.static = [self.size, self.source, wiki, self.sim[:,0], self.sim.sum(1),
                       np.array([len(d['url']) for d in corpus])]

    def transform(self, x, entity):
        p,c,t,g = entity
        base = (p+.3*c+.1*t+.6*g)*np.exp(-.1*self.size-.05*self.source)
        semantic = np.maximum(1/(x[:,13]+5), .6/(x[:,16]+5))
        passage = np.maximum(1/(x[:,1]+5), .6/(x[:,4]+5))
        prior = np.exp(-.15*self.size-.1*self.source)
        seeds = [semantic, passage, 1/(5+ranks(base)), (semantic+passage)*prior]
        values = [*x.T,*entity,*self.static,base, ranks(base),prior]
        for score in seeds:
            support = self.sim * score[self.links]
            strength = support.sum(1)
            peak = support.max(1)
            values += [score, strength, peak, ranks(strength), ranks(peak),
                       strength/(.1+self.sim.sum(1)), (score + strength)*prior]
        hybrid = sum(seeds)
        values += [hybrid,ranks(hybrid),hybrid*prior]
        # Apply the same selection to both splits, without injecting positives.
        pool = np.unique(np.concatenate([np.argsort(-s,kind='stable')[:200]
                                        for s in (base, hybrid, semantic, passage, g, strength/(.1+self.sim.sum(1)))]))
        return np.stack(values,axis=1)[pool].astype('f'), pool, base[pool], hybrid[pool]*prior[pool]


def dataset(f, split):
    questions = rows(split)
    path = ROOT/f'.local/entity_{split}.npy'
    expected = {'questions': [q['id'] for q in questions], 'docs': list(f.docs)}
    if json.loads(path.with_suffix('.json').read_text()) != expected:
        raise ValueError('Invalid entity feature order')
    ent = np.load(path)
    return [(q['id'], *f.transform(np.load(CACHE/f"{split}_{q['id']}.npy"),e))
            for q,e in zip(questions,ent,strict=True)]


def labels(split):
    if split not in ('train','dev'):
        raise ValueError('Train or validation labels only')
    return {r['id']:r for r in map(json.loads,(DATA/f'{split}_labels.jsonl').read_text().splitlines())}


def fit(train, docs, target, y):
    x = np.concatenate([r[1] for r in train])
    outcomes = np.concatenate([np.isin(docs[r[2]], y[r[0]][target]) for r in train])
    model = HistGradientBoostingClassifier(max_iter=75, max_leaf_nodes=7,
        min_samples_leaf=30, l2_regularization=2., learning_rate=.085,
        early_stopping=False, random_state=2026)
    return model.fit(x,outcomes,sample_weight=np.where(outcomes,10.,1.))


def score(models, r):
    _,x,idx,b,h = r
    a,e = [m.predict_proba(x)[:,1] for m in models]
    return {'entity':b,'hybrid':h,'gold':a,'evidence':e,'joint':np.sqrt(a*e),
            'blend':np.sqrt(a*e)*np.maximum(.001,b), 'dense_joint':np.sqrt(a*e)*(h+.015)}


def train_models(train,docs,y):
    return [fit(train,docs,k,y) for k in ('gold_doc_ids','evidence_doc_ids')]


def predict(models, data, docs):
    return {r[0]: {k:docs[r[2][np.argsort(-s,kind='stable')[:100]]].tolist()
                   for k,s in score(models,r).items()} for r in data}


def metrics(pred, truth):
    assert pred.keys()==truth.keys()
    result = {}
    for k in next(iter(pred.values())):
        result[k]={}
        for n in (1,5,10,50,100):
            result[k][str(n)] = sum(bool(set(p[k][:n]) & set(truth[i]['gold_doc_ids'])) for i,p in pred.items())
        result[k]['recall'] = np.mean([len(set(p[k][:10]) & set(truth[i]['evidence_doc_ids']))/len(truth[i]['evidence_doc_ids']) for i,p in pred.items()])
    return result


def main():
    f = Features()
    train = dataset(f,'train')
    y = labels('train')
    oof = {}
    for a,b in KFold(5,shuffle=True,random_state=42).split(train):
        models = train_models([train[i] for i in a],f.docs,y)
        oof.update(predict(models,[train[i] for i in b],f.docs))
    cv = metrics(oof,y)
    selected = max(cv,key=lambda k:(cv[k]['10'],cv[k]['recall']))
    print('train OOF',cv,selected,flush=True)
    models = train_models(train,f.docs,y)
    dev = dataset(f,'dev')
    pred = predict(models,dev,f.docs)
    scores = metrics(pred,labels('dev'))
    print('dev',scores)
    (ROOT/'output/learn_rank.json').write_text(json.dumps(dict(cv=cv,selected=selected,dev=scores,predictions=pred),indent=2))


if __name__ == '__main__':
    main()
