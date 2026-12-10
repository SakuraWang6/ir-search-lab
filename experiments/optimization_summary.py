"""Independent dev comparison of measured runs and reranking-only ablations."""
from collections import Counter
import json
import math

from experiments.learn_rank import ROOT, labels

OUT = ROOT/'output'


def read(name):
    return json.loads((OUT/name).read_text())


def rows(name):
    items = list(map(json.loads,(OUT/name).read_text().splitlines()))
    if len(items)!=50 or len({r['id'] for r in items})!=50:
        raise ValueError(name)
    return {r['id']:r for r in items}


def rank(docs,gold):
    return next((i for i,d in enumerate(docs,1) if d in gold),None)


def evaluate(pred,truth,baseline):
    if pred.keys()!=truth.keys() or baseline.keys()!=truth.keys():
        raise ValueError('Incomplete questions')
    paired = Counter()
    missing = []
    hits = 0
    recall = 0
    for q,label in truth.items():
        docs = pred[q]
        if len(set(docs))!=len(docs) or len(docs)<10:
            raise ValueError(q)
        gold = set(label['gold_doc_ids'])
        ev = set(label['evidence_doc_ids'])
        before = bool(set(baseline[q][:10])&gold)
        after = bool(set(docs[:10])&gold)
        paired[['missed_both','added','lost','kept'][2*int(before)+int(after)]] += 1
        hits += after
        recall += len(set(docs[:10])&ev)/len(ev)
        if not after:
            missing.append(dict(id=q,first_gold_in_100=rank(docs[:100],gold),
                                other_evidence_in_10=len(set(docs[:10])&ev)))
    return dict(hits=hits,queries=len(pred),hit10=hits/len(pred),recall=recall/len(pred),
                delta_vs_p3=paired,needed_for_target=max(0,math.ceil(.85*len(pred))-hits),misses=missing)


def main():
    truth = labels('dev')
    baseline = {i:r['doc_ids'] for i,r in rows('dev_p3/results.jsonl').items()}
    results = {}
    for folder,source in [('dev_bridge_gold','bridge'),('dev_fusion_pair_30','fusion_graph'),
                          ('dev_semantic_reader','semantic_fusion'),
                          ('dev_semantic_voted','semantic_judged')]:
        stats = read(folder+'/metrics.json')
        raw = rows(folder+'/results.jsonl')
        pred = read(source+'.json')['predictions']
        if source=='bridge':
            pred = {i:p['gold'] for i,p in pred.items()}
        if any(raw[i]['doc_ids']!=v[:10] for i,v in pred.items()):
            raise ValueError(f'Online/offline mismatch: {folder}')
        res = evaluate(pred,truth,baseline)
        if not (math.isclose(res['hit10'],stats['gold_hit_at_10']) and
                math.isclose(res['recall'],stats['evidence_recall_at_10'])):
            raise ValueError('Official metric mismatch')
        res.update(seconds=stats['mean_elapsed_seconds'],answer_em=stats['answer_em'],
                   status=Counter(r['status'] for r in raw.values()))
        results[folder] = res
    replay = {}
    for name in ('fusion_judged','semantic_judged'):
        data = read(name+'.json')
        chosen = data['selected']
        res = evaluate(data['predictions'],truth,baseline)
        assert res['hits']==data['dev'][chosen]['10']
        replay[chosen] = res
    result = dict(scope='Repeated dev configuration selection. No test metrics.',
                  target_hits=43,measured=results,offline_selected=replay,
                  rewrite=read('positive_search_comparison.json')['metrics'])
    (OUT/'optimization_summary.json').write_text(json.dumps(result,indent=2))
    for k,v in {**results,**replay}.items():
        print(k,v['hits'],round(v['recall'],4),v['delta_vs_p3'])


if __name__ == '__main__':
    main()
