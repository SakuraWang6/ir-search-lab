"""Rank fusion on independently trained graph models and optional local judgments."""
import json
from pathlib import Path

from experiments.learn_rank import ROOT, labels, metrics

OUT = ROOT/'output'


def combine(anchor,aux,k=10):
    """Two equal votes. Resolve ties by anchor order, then by secondary order."""
    scores = {}
    for ranking in (anchor,aux):
        for pos,d in enumerate(ranking[:100],1):
            scores[d] = scores.get(d,0.) + 1/(k+pos)
    return sorted(scores,key=lambda d:-scores[d])[:100]


def promote(anchor,chosen,quota):
    if not 0 <= quota <= 5:
        raise ValueError('Only up to five votes allowed')
    return list(dict.fromkeys(anchor[:10-quota]+chosen[:quota]+anchor))


def predictions(left,right,judgments=None):
    if left.keys()!=right.keys() or (judgments is not None and judgments.keys()!=left.keys()):
        raise ValueError('Mismatched runs')
    outputs = {}
    for i,m in left.items():
        anchor = m['gold']
        both = {'bridge':anchor}
        for key in ('balanced','weak','answer','joint','pair'):
            for k in (1,10,30,60):
                both[f'{key}_{k}'] = combine(anchor,right[i][key],k)
        if judgments is not None:
            row = judgments[i]
            if row['candidates']!=anchor[:25] or not set(row['chosen']).issubset(anchor[:25]):
                raise ValueError('Unexpected judge input')
            for k in ('bridge','pair_10','pair_30','balanced_1'):
                for quota in (1,3,5):
                    both[f'{k}_vote{quota}'] = promote(both[k],row['chosen'],quota)
        outputs[i] = both
    return outputs


def main(use_judge):
    read = lambda n: json.loads((OUT/f'{n}.json').read_text())['predictions']
    votes = None
    if use_judge:
        records = list(map(json.loads,(OUT/'list_judgments.jsonl').read_text().splitlines()))
        if len(records)!=50:
            raise ValueError('Wait for all judgments')
        votes = {r['id']:r for r in records}
    runs = predictions(read('bridge'),read('balanced'),votes)
    truth = labels('dev')
    results = metrics(runs,truth)
    key = max(results,key=lambda name:(results[name]['10'],results[name]['recall']))
    result = dict(scope='dev configuration selection, no independent test estimate',
                  selected=key,dev=results,predictions={i:d[key] for i,d in runs.items()})
    if votes:
        result['usage'] = {k:sum(r[k] for r in records) for k in ('input_tokens','output_tokens','elapsed')}
    dest = 'fusion_judged' if votes else 'fusion_graph'
    (OUT/f'{dest}.json').write_text(json.dumps(result,indent=2))
    print(key,results[key])


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--judge',action='store_true')
    main(ap.parse_args().judge)
