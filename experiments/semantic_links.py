"""Corpus-only semantic neighbors for paraphrased or implicit references."""
import hashlib
import json

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.model_selection import KFold
from sklearn.preprocessing import normalize

from experiments.balanced import Balanced, make_data, fit, predict
from experiments.learn_rank import ROOT, labels, metrics
from src.index import fingerprint
from src.passages import PATH
from src.sparse import Sparse
from training.dense_models import MODELS

DEST = ROOT/'.local/semantic_links.npz'


def neighbors(vectors,k):
    x = normalize(vectors - vectors.mean(0))
    links, weights = [], []
    # Block the product to bound temporary storage.
    for i in range(0,len(x),256):
        scores = x[i:i+256] @ x.T
        scores[np.arange(len(scores)),i+np.arange(len(scores))] = -1
        top = np.argpartition(-scores,k,axis=1)[:,:k]
        vals = np.take_along_axis(scores,top,axis=1)
        # Relative weights discount hub similarities near the neighborhood cutoff.
        links.append(top)
        weights.append(np.maximum(vals-vals.min(1,keepdims=True),0))
    return np.vstack(links),np.vstack(weights)


def build():
    index = Sparse()
    key = hashlib.sha256(PATH.read_bytes())
    key.update((fingerprint()+MODELS['bge'][1]+'fp16-cls-v1').encode())
    directory = ROOT/'.local/dense'/key.hexdigest()
    vec = np.concatenate([np.load(directory/f'{i}.npy',allow_pickle=False)
                          for i in range(0,len(index.spans),2048)])
    if vec.shape != (len(index.spans),384):
        raise ValueError('Dense cache does not match the passage map')
    avg = np.add.reduceat(vec,index.first,axis=0,dtype='f')/(index.ends-index.first).astype('f')[:,None]
    intro = vec[index.first].astype('f')
    data = dict(docs=index.docs)
    for i,x in enumerate([avg,intro]):
        data[f'links{i}'],data[f'weights{i}'] = neighbors(x,48)
    np.savez(DEST,**data)


class Semantic(Balanced):
    def __init__(self):
        super().__init__()
        graph = np.load(DEST)
        if not np.array_equal(self.docs,graph['docs']):
            raise ValueError('Check the semantic graph corpus order')
        n = len(self.docs)
        self.semantic = []
        for i in range(2):
            idx,weights = graph[f'links{i}'],graph[f'weights{i}']
            mat = csr_matrix((weights.ravel(),(np.arange(n).repeat(idx.shape[1]),idx.ravel())),shape=(n,n))
            self.semantic.extend((mat,mat.T.tocsr()))

    def prepare(self,question,x,entity):
        data,pool,b,h = super().prepare(question,x,entity)
        anchor = self.walk.features(x,entity)[5]
        signals = np.stack([1/(5+x[:,1]),1/(5+x[:,13]),1/(5+x[:,16]),
                            np.maximum(anchor-np.partition(anchor,-100)[-100],0)],axis=1)
        extra = []
        for graph in self.semantic:
            sub = graph[pool]
            strength = np.asarray(sub.sum(axis=1)).ravel()
            values = sub @ signals
            extra.extend([strength,*values.T,*(values/(strength[:,None]+.01)).T])
        return np.column_stack([data,*extra]).astype('f'),pool,b,h


def main():
    build()
    f = Semantic()
    train = make_data(f,'train')
    y = labels('train')
    oof = {}
    for a,b in KFold(5,shuffle=True,random_state=42).split(train):
        models = fit([train[i] for i in a],f.docs,y)
        oof.update(predict(models,[train[i] for i in b],f.docs))
        print(len(oof),flush=True)
    cv = metrics(oof,y)
    models = fit(train,f.docs,y)
    joblib.dump(models,ROOT/'output/semantic_links.joblib',compress=3)
    pred = predict(models,make_data(f,'dev'),f.docs)
    dev = metrics(pred,labels('dev'))
    print(cv,dev)
    (ROOT/'output/semantic_links.json').write_text(json.dumps(dict(cv=cv,dev=dev,predictions=pred),indent=2))


if __name__ == '__main__':
    main()
