"""Query-balanced supervision and complementary lexical evidence for graph ranking."""
import json
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold

from experiments.bridge import Bridge
from experiments.entity_genre import Genre
from experiments.entity_walk import EntityWalk
from experiments.clues import CACHE, rows
from experiments.learn_rank import ROOT, labels, metrics, ranks


class Balanced(Bridge):
    def __init__(self):
        super().__init__()
        self.genre = Genre()
        self.walk = EntityWalk(self.entities)

    def prepare(self,question,x,entity):
        data,pool,b,h = super().transform(x,entity)
        fields = self.genre.features(question)
        walk = self.walk.features(x,entity)
        genre = walk[5] * np.exp(.85*fields[0]+.15*fields[1]+.1*fields[3])
        extra = [*fields,*walk,genre,ranks(genre)]
        for w in (walk[5],walk[8]):
            extra.append(ranks(w))
        # Relevance of a candidate's neighbors on *other* clues, allowing
        # candidate and support documents to cover different terms.
        for graph in self.graphs[:2]:
            weighted = graph @ fields.T
            extra.extend(weighted.T)
        return np.column_stack((data,np.stack(extra,axis=1)[pool])).astype('f'),pool,b,h


def make_data(f,split):
    qs = rows(split)
    path = ROOT/f'.local/entity_{split}.npy'
    if json.loads(path.with_suffix('.json').read_text()) != dict(
            questions=[q['id'] for q in qs],docs=list(f.docs)):
        raise ValueError('Invalid entity cache')
    return [(q['id'],*f.prepare(q['question'],np.load(CACHE/f"{split}_{q['id']}.npy"),e))
            for q,e in zip(qs,np.load(path),strict=True)]


def weights(docs,truth,task):
    gold = np.isin(docs,truth['gold_doc_ids'])
    evidence = np.isin(docs,truth['evidence_doc_ids'])
    # Reduce the influence of questions that have many interchangeable positives.
    if task=='balanced':
        return gold,np.where(gold,20/max(1,gold.sum()),1.)
    if task=='weak':
        return evidence,np.where(gold,12.,np.where(evidence,3.,1.))
    if task=='answer':
        return gold,np.where(gold,10.,1.)
    raise ValueError(task)


def fit(data,docs,y):
    x = np.concatenate([r[1] for r in data])
    models = []
    for task in ('balanced','weak','answer'):
        targets,wt = zip(*(weights(docs[r[2]],y[r[0]],task) for r in data))
        model = HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=7,
                min_samples_leaf=30,l2_regularization=2.,learning_rate=.085,
                early_stopping=False,random_state=2026)
        model.fit(x,np.concatenate(targets),sample_weight=np.concatenate(wt))
        models.append(model)
    return models


def score(models,x):
    a,b,c = [model.predict_proba(x)[:,1] for model in models]
    return dict(balanced=a,weak=b,answer=c,joint=np.cbrt(a*b*c),pair=np.sqrt(a*b))


def predict(models,data,docs):
    return {r[0]: {k:docs[r[2][np.argsort(-s,kind='stable')[:100]]].tolist()
                   for k,s in score(models,r[1]).items()} for r in data}


def main():
    f = Balanced()
    train = make_data(f,'train')
    y = labels('train')
    pred = {}
    for a,b in KFold(5,shuffle=True,random_state=42).split(train):
        models = fit([train[i] for i in a],f.docs,y)
        pred.update(predict(models,[train[i] for i in b],f.docs))
        print('fold',len(pred),flush=True)
    cv = metrics(pred,y)
    selected = max(cv,key=lambda k:(cv[k]['10'],cv[k]['recall']))
    print('cv',selected,cv,flush=True)
    models = fit(train,f.docs,y)
    joblib.dump(models,ROOT/'output/balanced.joblib',compress=3)
    pred = predict(models,make_data(f,'dev'),f.docs)
    dev = metrics(pred,labels('dev'))
    print('dev',dev)
    (ROOT/'output/balanced.json').write_text(json.dumps(dict(cv=cv,selected=selected,dev=dev,predictions=pred),indent=2))


if __name__ == '__main__':
    main()
