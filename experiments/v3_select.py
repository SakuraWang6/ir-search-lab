"""Lock the challenger from out-of-fold training predictions before dev."""
import hashlib
import json
import numpy as np
from experiments.v3_oof import OUT
from experiments.v3_rerank import candidates
from experiments.v3_fusion import CONFIGS, fuse
from experiments.v3_calibrate import crossfit
from src.index import ROOT

LOCK = OUT/'frozen.json'
# Direct replacement and single-signal runs are diagnostics. The challenger
# must retain graph retrieval and incorporate both expanded candidates and Qwen.
CHALLENGERS = ('rrf_light','rrf_equal','hop_light','hop_equal','reserve','hop_reserve','cite_light','cite_equal','calibrated')


def signatures():
    paths = [p for sub in ('src','experiments','training') for p in (ROOT/sub).glob('*.py')]
    paths += [ROOT/'training/reranker_hashes.json',ROOT/'output/bridge.joblib',
              ROOT/'output/semantic_links.joblib',ROOT/'output/list_judgments.jsonl']
    paths += [ROOT/'.local/course/datas'/f for f in ('train.jsonl','train_labels.jsonl')]
    paths += [ROOT/'.local/course/corpus/documents.jsonl']
    paths += [ROOT/'.local/citation_links_v2.json',OUT/'train_citation_trace.json']
    paths += [OUT/f for f in ('train_base.json','train_hop.json','train_rerank.jsonl','folds.json')]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def measure(pred,truth):
    if pred.keys()!=truth.keys():
        raise ValueError('Incomplete run')
    hits = {k:0 for k in (1,5,7,10,25,100)}
    recall = []
    for i,docs in pred.items():
        if len(set(docs))!=len(docs) or len(docs)<10:
            raise ValueError('Invalid list')
        for k in hits:
            hits[k]+=bool(set(docs[:k]).intersection(truth[i]['gold_doc_ids']))
        ev = set(truth[i]['evidence_doc_ids'])
        recall.append(len(set(docs[:10])&ev)/len(ev))
    return {**{f'hit{k}':n for k,n in hits.items()},'evidence_recall':float(np.mean(recall))}


def key(summary):
    # Most of the historical 7B slate is filled from the graph prefix; the
    # exact number depends on overlap. Use both cutoffs, then prefer recall.
    return summary['hit10']+summary['hit7'],summary['hit10'],summary['evidence_recall']


def select():
    base,hop = [json.loads((OUT/f'train_{n}.json').read_text()) for n in ('base','hop')]
    raw = list(map(json.loads,(OUT/'train_rerank.jsonl').read_text().splitlines()))
    point = {r['id']:r for r in raw}
    folds = json.loads((OUT/'folds.json').read_text())
    held = [i for fold in folds for i in fold['heldout']]
    if len(held)!=100 or len(set(held))!=100 or len(raw)!=100 or set(held)!=set(base) or not base.keys()==hop.keys()==point.keys():
        raise ValueError('Require all 100 training queries')
    for fold in folds:
        if set(fold['fit'])!=set(base)-set(fold['heldout']) or len(fold['heldout'])!=20:
            raise ValueError('Overlapping folds')
    for i,r in point.items():
        if (r['docs']!=candidates(base[i],hop[i]) or len(r['docs'])!=len(r['logits'])
                or not np.isfinite(r['logits']).all()):
            raise ValueError('Stale pointwise run')
    citations = json.loads((OUT/'train_citation_trace.json').read_text())['base']
    for i,h in hop.items():
        h['citations'] = [r['doc_id'] for r in citations[i]]
    predictions = {m:{i:fuse(base[i],hop[i],point[i],m) for i in base} for m in CONFIGS}
    truth = {r['id']:r for r in map(json.loads,(ROOT/'.local/course/datas/train_labels.jsonl').read_text().splitlines())}
    # Per-iteration hits have a unique rank even for repeated terms.
    unique = {i:dict(history=[dict(hits=list(dict.fromkeys(s['hits']))) for s in h['history']])
              for i,h in hop.items()}
    predictions['calibrated'],weights = crossfit(folds,base,unique,point,truth)
    stats = {m:measure(p,truth) for m,p in predictions.items()}
    selected = max(CHALLENGERS,key=lambda m:key(stats[m]))
    result = dict(calibration=weights,split='train',selected=selected,diagnostics=stats,
                  selection='max hit10+hit7, then hit10, then evidence recall. 7B vote quota fixed at 3.',
                  code_and_inputs=signatures())
    with LOCK.open('x') as f:
        json.dump(result,f,indent=2)
    LOCK.with_suffix('.sha256').write_text(hashlib.sha256(LOCK.read_bytes()).hexdigest())
    print(selected,stats)


def check():
    if hashlib.sha256(LOCK.read_bytes()).hexdigest()!=LOCK.with_suffix('.sha256').read_text():
        raise ValueError('Frozen configuration changed')
    config = json.loads(LOCK.read_text())
    if (config['split']!='train' or config['selected'] not in CHALLENGERS
            or config['selected']!=max(CHALLENGERS,key=lambda m:key(config['diagnostics'][m]))
            or config['code_and_inputs']!=signatures()):
        raise ValueError('Run does not match the locked experiment')
    return config['selected']


if __name__=='__main__':
    select()
