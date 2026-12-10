"""Read-only post-evaluation diagnostics. This does not choose any model."""
import json
import math
from collections import Counter

from experiments.v3_fusion import final, fuse
from experiments.v3_select import OUT, check, measure
from src.index import ROOT

RUN = OUT/'dev_locked'


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return list(map(json.loads,path.read_text().splitlines()))


def pos(docs,targets):
    return next((i for i,d in enumerate(docs,1) if d in targets),None)


def audit():
    official = read(RUN/'metrics.json')
    selected = check()
    if official['queries']!=50 or official['split']!='dev' or official['method']!='ir-v3-'+selected:
        raise ValueError('Require the completed locked dev run')
    current = rows(RUN/'results.jsonl')
    previous = rows(ROOT/'output/dev_semantic_voted/results.jsonl')
    if len(current)!=50 or [r['id'] for r in current]!=[r['id'] for r in previous]:
        raise ValueError('Query sets do not match')
    truth = {r['id']:r for r in rows(ROOT/'.local/course/datas/dev_labels.jsonl')}
    buckets = ('previous','graph','hop','citation','point','pre_vote','locked')
    predictions = {m:{} for m in buckets}
    details = []
    paired = Counter()
    for before,after in zip(previous,current,strict=True):
        i = after['id']
        events = {r['tool']:r['output'] for r in rows(RUN/'traces'/f'{i}.jsonl')}
        graph = events['graph_fusion']['doc_ids']
        point = events['qwen3_rerank']
        hop = events['iterative_search']
        hop['citations'] = [r['doc_id'] for r in events['citation_search']['paths']]
        votes = events['fixed_list_judge']['chosen']
        if final(graph,votes)[:10]!=before['doc_ids']:
            raise ValueError('Anchor has drifted')
        pre = fuse(graph,hop,point,selected) if selected!='calibrated' else None
        if selected=='calibrated':
            from experiments.v3_calibrate import rank
            pre = rank(read(OUT/'frozen.json')['calibration'],graph,hop,point)
        ranked = final(pre,votes)
        if ranked[:10]!=after['doc_ids']:
            raise ValueError('Staged reconstruction mismatch')
        for name,docs in zip(buckets,[before['doc_ids'],graph,
                fuse(graph,hop,point,'hop'),fuse(graph,hop,point,'cite_only'),fuse(graph,hop,point,'point'),pre,ranked],strict=True):
            predictions[name][i] = docs
        gold = set(truth[i]['gold_doc_ids'])
        old = bool(gold.intersection(before['doc_ids']))
        new = bool(gold.intersection(after['doc_ids']))
        change = ('missed_both','gained','lost','kept')[2*int(old)+int(new)]
        paired[change]+=1
        if not old or not new:
            details.append(dict(id=i,change=change,graph=pos(graph,gold),
                hop_ranks=[pos(stage['hits'],gold) for stage in hop['history']],
                in_scored_pool=bool(gold.intersection(point['docs'])),
                point=pos(predictions['point'][i],gold),pre_vote=pos(pre,gold),
                final=pos(ranked,gold)))
    scores = {k:measure(v,truth) for k,v in predictions.items()}
    if (not math.isclose(scores['locked']['hit10']/50,official['gold_hit_at_10']) or
        not math.isclose(scores['locked']['evidence_recall'],official['evidence_recall_at_10'])):
        raise ValueError('Official metric mismatch')
    prior_misses = [d for d in details if d['change'] in ('gained','missed_both')]
    return dict(split='dev',selected=selected,counts=scores,paired=paired,
        prior_misses_in_qwen3_pool=sum(d['in_scored_pool'] for d in prior_misses),
        needed_for_over_95=max(0,48-scores['locked']['hit10']),details=details,
        note='Hits are counts out of 50. Only locked is the new result. Other rankings are predeclared diagnostics.')


if __name__=='__main__':
    result = audit()
    (OUT/'audit.json').write_text(json.dumps(result,indent=2))
    print(result['selected'],result['paired'],result['counts']['locked'])
