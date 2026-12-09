"""Tune one passage-based hybrid ranking rule using only train."""
from collections import defaultdict
from itertools import product
import json

from src.index import ROOT
from src.sparse import Sparse
from src.dense import Dense
from src.ranking import clauses, ids, ordered


def select():
    data = ROOT/".local/course/datas"
    sparse, dense = Sparse(), Dense()
    predictions = {}
    for line in (data/"train.jsonl").read_text().splitlines():
        row = json.loads(line)
        query = row["question"]
        lexical = sparse.best(sparse.scores(query))
        sub = [sparse.best(sparse.scores(part)) for part in clauses(query)]
        vectors = dense.search(query)
        configs={}
        for constant, boost in product((3,10,30,60),(0,.25,.5,1.,1.5)):
            scores=defaultdict(float)
            routes = [(1.,lexical)]+[(.5/len(sub),hits) for hits in sub]
            if boost:
                routes.append((boost,vectors))
            for weight,hits in routes:
                for i,h in enumerate(hits,1):
                    scores[h["doc_id"]]+=weight*(constant+1)/(constant+i)
            configs[(constant,boost)] = ids(ordered(scores,10))
        predictions[row["id"]]=configs
    labels=list(map(json.loads,(data/"train_labels.jsonl").read_text().splitlines()))
    if len(predictions)!=100 or set(predictions)!={l["id"] for l in labels}:
        raise ValueError("Incomplete train grid")
    report=[]
    for key in configs:
        hits = 0
        recall = 0
        for label in labels:
            docs = set(predictions[label["id"]][key])
            hits+=int(bool(docs.intersection(label["gold_doc_ids"])))
            ev=set(label["evidence_doc_ids"])
            recall+=len(docs & ev)/len(ev)/100
        report.append(dict(k=key[0], bge=key[1], hit10=hits, recall=recall))
    report.sort(key=lambda m:(m["hit10"],m["recall"]),reverse=True)
    (ROOT/"output/train_dense_fusion.json").write_text(json.dumps(report,indent=2))
    print(report[:5])


if __name__=="__main__":
    select()
