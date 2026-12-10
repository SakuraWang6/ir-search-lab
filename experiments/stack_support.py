"""Cross-fitted second-stage answer ranking with support from predicted evidence.

The first-stage models never train on the queries they featurize for stage two.
"""
import json
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold

from experiments.balanced import Balanced, make_data, fit, weights
from experiments.learn_rank import ROOT, labels, metrics, ranks


def support_features(f,row,models):
    _,x,pool,_,_ = row
    a,b,c = [m.predict_proba(x)[:,1] for m in models]
    seed = np.zeros((len(f.docs),3),dtype='f')
    seed[pool] = np.column_stack([a,b,c])
    votes = [a,b,c,np.sqrt(a*b),ranks(a),ranks(b),ranks(c)]
    for graph in f.graphs:
        # Condition on the retrieved neighborhood. A peripheral page may
        # be endorsed by one strong bridge even when its own score is low.
        local = graph[pool]
        degree = local @ np.ones(len(f.docs),dtype='f')
        support = local @ seed
        avg = support/(.05+degree[:,None])
        peak = local.multiply(seed[:,1]).max(axis=1).toarray().ravel()
        votes.extend([*support.T,*avg.T,peak,degree,ranks(peak),ranks(avg[:,1]),
                      ranks(support[:,1]),support[:,1]/(.05+b)])
    # Lexical and semantic ranks, plus graph priors and genre scores.
    return np.column_stack([*votes,x[:,:34],x[:,-24:]]).astype('f')


def second_level(x,y,w):
    model = HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=5,min_samples_leaf=35,
                learning_rate=.085,l2_regularization=3,early_stopping=False,random_state=2026)
    return model.fit(x,y,sample_weight=w)


def score(f,row,first,second):
    z = support_features(f,row,first)
    a,b,c = z[:,:3].T
    u,v = [m.predict_proba(z)[:,1] for m in second]
    base = np.cbrt(a*b*c)
    return dict(answer=u, mixed=v, stack=np.sqrt(u*v), blend=base*np.sqrt(u*v), guarded=c*np.sqrt(u*v))


def main():
    f = Balanced()
    data = make_data(f,'train')
    truth = labels('train')
    blocks = [None]*len(data)
    for a,b in KFold(5,shuffle=True,random_state=42).split(data):
        first = fit([data[i] for i in a],f.docs,truth)
        for j in b:
            blocks[j] = support_features(f,data[j],first)
        print('held out',len(b),flush=True)
    x = np.concatenate(blocks)
    second = []
    for target in ('answer','weak'):
        labels_by_query = [weights(f.docs[r[2]],truth[r[0]],target) for r in data]
        y,w = zip(*labels_by_query)
        second.append(second_level(x,np.concatenate(y),np.concatenate(w)))
    joblib.dump(second,ROOT/'output/stack_support.joblib',compress=3)
    first = joblib.load(ROOT/'output/balanced.joblib')
    pred = {}
    for r in make_data(f,'dev'):
        pred[r[0]] = {k:f.docs[r[2][np.argsort(-v,kind='stable')[:100]]].tolist()
                      for k,v in score(f,r,first,second).items()}
    dev = metrics(pred,labels('dev'))
    print(dev)
    (ROOT/'output/stack_support.json').write_text(json.dumps(dict(dev=dev,predictions=pred),indent=2))


if __name__ == '__main__':
    main()
