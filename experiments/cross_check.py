"""Can a pre-existing cross-encoder complement the 7B list without losing hits?"""
import json
from experiments.optimization_summary import OUT, read, rows, evaluate, labels


def boost(anchor,other,weight):
    # Keep the first seven stable. Use reciprocal rank only to resolve the tail.
    support = {d:1/(10+i) for i,d in enumerate(other,1)}
    score = {d:1/(10+i)+weight*support.get(d,0) for i,d in enumerate(anchor,1)}
    return anchor[:7]+sorted(anchor[7:],key=lambda d:-score[d])


def main():
    anchor = read('semantic_judged.json')['predictions']
    rerank = {i:v['doc_ids'] for i,v in rows('dev_r2/results.jsonl').items()}
    predictions = {'voted':anchor}
    for w in (.25,.5,1.):
        predictions[f'boost_{w}'] = {i:boost(v,rerank[i],w) for i,v in anchor.items()}
    # Also try a fixed cross-encoder slot, regardless of graph agreement.
    predictions['one_slot'] = {i:list(dict.fromkeys(v[:9]+rerank[i]+v)) for i,v in anchor.items()}
    from experiments.fusion_graph import combine, promote
    votes = rows('list_judgments.jsonl')
    graph = read('bridge.json')['predictions']
    semantic = read('semantic_links.json')['predictions']
    # Test the opposite order as well. Protect the judge's recommendations
    # while letting the cross-encoder compete with the graph for the prefix.
    for w in (.25,.5,1.):
        current = {}
        for i in anchor:
            initial = combine(graph[i]['gold'],semantic[i]['joint'],30)
            scores = {d:1/(10+j) for j,d in enumerate(initial,1)}
            for j,d in enumerate(rerank[i],1):
                scores[d] = scores.get(d,0.)+w/(10+j)
            ordered = sorted(scores,key=lambda d:-scores[d])
            current[i] = promote(ordered,votes[i]['chosen'],3)
        predictions[f'before_{w}'] = current
    y = labels('dev')
    result = {k:evaluate(v,y,anchor) for k,v in predictions.items()}
    for k,v in result.items():
        v['delta_vs_voted'] = v.pop('delta_vs_p3')
        print(k,v['hits'],v['delta_vs_voted'],v['recall'])
    (OUT/'cross_check.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
