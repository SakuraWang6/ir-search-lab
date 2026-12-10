"""Compare corpus semantic links and the same RRF configurations as lexical links."""
import argparse
import json

from experiments.fusion_graph import OUT, combine, promote
from experiments.learn_rank import labels, metrics


def main(judge):
    graph = json.loads((OUT/'bridge.json').read_text())['predictions']
    semantic = json.loads((OUT/'semantic_links.json').read_text())['predictions']
    votes = {}
    if judge:
        raw = list(map(json.loads,(OUT/'list_judgments.jsonl').read_text().splitlines()))
        votes = {r['id']:r for r in raw}
        if len(raw)!=50 or votes.keys()!=graph.keys():
            raise ValueError('Incomplete listwise run')
    predictions = {}
    for i,m in graph.items():
        anchor = m['gold']
        variants = {f'semantic_{key}_{k}':combine(anchor,s,k)
                    for key,s in semantic[i].items() for k in (1,10,30,60)}
        if judge:
            if votes[i]['candidates']!=anchor[:25]:
                raise ValueError('Unexpected candidate set')
            for base in ('semantic_pair_10','semantic_joint_30'):
                for n in (1,3,5):
                    variants[f'{base}_vote{n}'] = promote(variants[base],votes[i]['chosen'],n)
        predictions[i] = variants
    results = metrics(predictions,labels('dev'))
    selected = max(results,key=lambda k:(results[k]['10'],results[k]['recall']))
    out = 'semantic_judged' if judge else 'semantic_fusion'
    (OUT/f'{out}.json').write_text(json.dumps(dict(split='dev',selected=selected,dev=results,
        predictions={i:r[selected] for i,r in predictions.items()}),indent=2))
    print(selected,results[selected])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--judge',action='store_true')
    main(ap.parse_args().judge)
