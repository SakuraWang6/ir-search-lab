"""Small train-only choice set. Do not select a second time on dev."""
import numpy as np

CONFIGS = ('anchor','hop','point','rrf_light','rrf_equal','hop_light','hop_equal','reserve','hop_reserve','cite_light','cite_equal','cite_only')


def order(row):
    return [row['docs'][i] for i in np.argsort(-np.array(row['logits']),kind='stable')]


def fuse(base,hop,row,method):
    if method not in CONFIGS:
        raise ValueError(method)
    if method=='anchor':
        return base
    point = order(row)
    stages = hop['history']
    support = [s['hits'] for s in stages]
    if method=='point':
        return point
    if method=='hop':
        return list(dict.fromkeys(base[:8]+(support[0][:2] if support else [])+base))
    weights = [(1.,base),(.45 if method.endswith('light') else 1.,point)]
    if method.startswith('cite_'):
        weights = [(1.,base),(1.,hop.get('citations',[]))]
        if method!='cite_only':
            weights.append((.45 if method=='cite_light' else 1.,point))
    if method.startswith('hop_'):
        weights.extend((.35/(i+1),ranking) for i,ranking in enumerate(support))
    scores = {}
    for w,ranking in weights:
        for i,d in enumerate(ranking,1):
            scores[d] = scores.get(d,0.)+w/(10+i)
    ranked = sorted(scores,key=lambda d:-scores[d])
    if method.endswith('reserve'):
        return list(dict.fromkeys(base[:5]+ranked[:4]+base+ranked))
    return ranked


def final(anchor,chosen):
    # Preserve the 7B quota fixed in the preceding version. Fill duplicate slots
    # from this experiment's independently selected anchor.
    return list(dict.fromkeys(anchor[:7]+chosen[:3]+anchor))
