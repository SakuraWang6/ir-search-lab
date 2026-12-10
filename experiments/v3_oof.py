"""Reproduce the existing pre-judge graph anchor out of fold, on train only."""
import json
import numpy as np
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingClassifier
from experiments.balanced import fit, make_data, score
from experiments.semantic_links import Semantic
from experiments.learn_rank import labels, ROOT
from experiments.fusion_graph import combine

OUT = ROOT/'output/v3'


def main():
    f = Semantic()
    train = make_data(f,'train')
    y = labels('train')
    dim = __import__('joblib').load(ROOT/'output/bridge.joblib')[0][0].n_features_in_
    output,folds = {},[]
    for a,b in KFold(5,shuffle=True,random_state=42).split(train):
        data = [train[i] for i in a]
        first = HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=7,
            min_samples_leaf=30,l2_regularization=2.,learning_rate=.085,
            early_stopping=False,random_state=2026)
        outcome = np.concatenate([np.isin(f.docs[r[2]],y[r[0]]['gold_doc_ids']) for r in data])
        first.fit(np.concatenate([r[1][:,:dim] for r in data]),outcome,
                  sample_weight=np.where(outcome,10.,1.))
        models = fit(data,f.docs,{r[0]:y[r[0]] for r in data})
        folds.append(dict(fit=[r[0] for r in data],heldout=[train[i][0] for i in b]))
        for i in b:
            q,x,pool,*_ = train[i]
            def order(values):
                return f.docs[pool[np.argsort(-values,kind='stable')[:100]]].tolist()
            left = order(first.predict_proba(x[:,:dim])[:,1])
            right = order(score(models,x)['joint'])
            output[q] = combine(left,right,30)
        print('held out',len(output),flush=True)
    assert set(output)==set(y) and len(output)==100
    OUT.mkdir(exist_ok=True)
    (OUT/'folds.json').write_text(json.dumps(folds))
    (OUT/'train_base.json').write_text(json.dumps(output))


if __name__=='__main__':
    main()
