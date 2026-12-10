"""Score candidate documents using support from distinct clue neighborhoods."""
from collections import Counter
from urllib.parse import urlsplit
import json

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import KFold

from experiments.entity_rank import EntityRank
from experiments.learn_rank import Features, labels, metrics, dataset, ranks, ROOT, CORPUS


class Bridge(Features):
    def __init__(self):
        super().__init__()
        self.entities = a = EntityRank()
        if a.docs != self.docs.tolist():
            raise ValueError('Document order mismatch')
        n = len(self.docs)
        title = csr_matrix((a.edge.astype('f'),(a.src,a.dst)),shape=(n,n))
        rare = csr_matrix((self.sim.ravel(),(np.arange(n).repeat(self.sim.shape[1]),self.links.ravel())),shape=(n,n))
        self.graphs = [title.T.tocsr(),title,rare.maximum(rare.T).tocsr()]
        for g in self.graphs:
            g.eliminate_zeros()
        corpus = list(map(json.loads,(CORPUS/'documents.jsonl').read_text().splitlines()))
        hosts = [urlsplit(r['url']).hostname or '' for r in corpus]
        counts = Counter(hosts)
        self.site = np.array([counts[h] for h in hosts])
        self.paths = np.array([urlsplit(r['url']).path.count('/') for r in corpus])

    def transform(self, x, entity):
        data, pool, base, hybrid = super().transform(x,entity)
        weight = np.exp(-.13*self.size-.09*self.source)
        lexical = np.maximum(entity[0],entity[1]*.9)
        semantic = np.maximum(1/(8+x[:,13]),.8/(8+x[:,16]))
        seeds = np.stack([lexical**5, semantic, (lexical**4+semantic*6)*weight,
                          (1/(5+x[:,4])+1/(5+x[:,1])+semantic)*weight],axis=1).astype('f')
        extra = [self.site,self.paths]
        for graph in self.graphs:
            strength = graph @ seeds
            degree = graph @ np.ones(len(x),dtype='f')
            normalized = strength/(.05+degree[:,None])
            extra += [degree,np.diff(graph.indptr),*strength.T,*normalized.T]
            for s in (strength[:,2],normalized[:,2],normalized[:,3]):
                extra.extend([ranks(s),ranks(s*weight)])
            hop = graph @ (normalized * weight[:,None])
            extra.extend(hop.T)
        return np.column_stack((data,np.stack(extra,axis=1)[pool])).astype('f'), pool, base, hybrid


def fit(train,docs,y):
    x = np.concatenate([r[1] for r in train])
    models = []
    for target in ['gold_doc_ids','evidence_doc_ids']:
        outcome = np.concatenate([np.isin(docs[r[2]],y[r[0]][target]) for r in train])
        for model in (HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=7,
                min_samples_leaf=30,l2_regularization=2.,learning_rate=.085,
                early_stopping=False,random_state=2026),
                ExtraTreesClassifier(n_estimators=120,min_samples_leaf=6,max_features=.25,
                                     n_jobs=3,random_state=42)):
            model.fit(x,outcome,sample_weight=np.where(outcome,10.,1.))
            models.append(model)
    return models


def scores(models,data):
    x = np.concatenate([r[1] for r in data])
    a,b,c,d = [m.predict_proba(x)[:,1] for m in models]
    g = np.sqrt(a*b)
    e = np.sqrt(c*d)
    j = np.sqrt(g*e)
    return dict(gold=a,forest=b,evidence=c,ef=d,g=g,e=e,j=j,ge=g*j,ee=e*j)


def predict(models,data,docs):
    values = scores(models,data)
    start = 0
    pred = {}
    for q,x,idx,base,hybrid in data:
        subset = slice(start,start+len(x))
        pred[q] = {k:docs[idx[np.argsort(-v[subset],kind='stable')[:100]]].tolist() for k,v in values.items()}
        start += len(x)
    return pred


def main():
    import joblib
    f = Bridge()
    train = dataset(f,'train')
    y = labels('train')
    oof = {}
    for a,b in KFold(5,shuffle=True,random_state=42).split(train):
        models = fit([train[i] for i in a],f.docs,y)
        oof.update(predict(models,[train[i] for i in b],f.docs))
        print('OOF',len(oof),flush=True)
    cv = metrics(oof,y)
    selected = max(cv,key=lambda k:(cv[k]['10'],cv[k]['recall']))
    print('train',cv,selected,flush=True)
    models = fit(train,f.docs,y)
    joblib.dump((models,selected),ROOT/'output/bridge.joblib',compress=3)
    pred = predict(models,dataset(f,'dev'),f.docs)
    result = metrics(pred,labels('dev'))
    print('dev',result)
    (ROOT/'output/bridge.json').write_text(json.dumps(dict(cv=cv,selected=selected,dev=result,predictions=pred),indent=2))


if __name__ == '__main__':
    main()
