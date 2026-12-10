"""Measure how distinctive each candidate is within the retrieved topic."""
from urllib.parse import urlsplit
import json
import numpy as np
from sklearn.model_selection import KFold
import joblib

from experiments.entity_rank import EntityRank
from experiments.entity_walk import EntityWalk
from experiments.learn_rank import (Features, ROOT, CORPUS, dataset, labels, metrics,
                                    ranks, train_models)


class Context(Features):
    def __init__(self):
        super().__init__()
        self.entities = EntityRank()
        self.walk = EntityWalk(self.entities)
        corpus = list(map(json.loads,(CORPUS/'documents.jsonl').read_text().splitlines()))
        self.hosts = np.unique([urlsplit(d['url']).hostname for d in corpus],return_inverse=True)[1]
        self.frequency = np.bincount(self.hosts)[self.hosts]
        self.degree = np.asarray(self.walk.graph.sum(axis=1)).ravel()

    def transform(self, x, entity):
        data,pool,base,hybrid = super().transform(x,entity)
        walk = self.walk.features(x,entity)
        features = [*walk, self.degree, self.frequency]
        for v in walk[2::3]:
            rank = ranks(v)
            features.extend([rank, v/max(1e-6,v.max())])
            # Remove the candidate's own contribution from its neighbors.
            nearby = self.sim*v[self.links]
            for a in (nearby.sum(1),nearby.max(1)):
                features.extend([a, ranks(a)])
            for k in [10,100,500]:
                hits = (rank<=k).astype('f')
                crowd = np.bincount(self.hosts, weights=hits)[self.hosts]-hits
                cluster = (self.sim*hits[self.links]).sum(1)
                features += [crowd, cluster, v/(1+.25*crowd), v/(1+cluster)]
        return np.column_stack([data,np.stack(features,axis=1)[pool]]).astype('f'),pool,walk[5,pool],walk[8,pool]


def score(models,r):
    _,x,idx,w,z = r
    gold,ev = [m.predict_proba(x)[:,1] for m in models]
    joint = np.sqrt(gold*ev)
    return dict(walk=w,second=z,gold=gold,ev=ev,joint=joint,
                support=joint*w, anchor=joint*w**3, mixed=joint*w*z, evidence=ev*w**2)


def predict(models,data,docs):
    return {r[0]: {k:docs[r[2][np.argsort(-s,kind='stable')[:100]]].tolist()
                   for k,s in score(models,r).items()} for r in data}


def main():
    f = Context()
    train = dataset(f,'train')
    y = labels('train')
    oof = {}
    for a,b in KFold(5,shuffle=True,random_state=42).split(train):
        models = train_models([train[i] for i in a],f.docs,y)
        oof.update(predict(models,[train[i] for i in b],f.docs))
    cv = metrics(oof,y)
    selected = max(cv,key=lambda k:(cv[k]['10'],cv[k]['recall']))
    print('cv',selected,cv,flush=True)
    models = train_models(train,f.docs,y)
    joblib.dump(models,ROOT/'output/context_rank.joblib',compress=3)
    pred = predict(models,dataset(f,'dev'),f.docs)
    results = metrics(pred,labels('dev'))
    print('dev',results)
    (ROOT/'output/context_rank.json').write_text(json.dumps(dict(cv=cv,selected=selected,dev=results,predictions=pred),indent=2))


if __name__ == '__main__':
    main()
