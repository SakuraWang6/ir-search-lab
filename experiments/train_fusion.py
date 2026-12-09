"""Choose a passage-first fusion weight from train questions before running dev."""
from collections import Counter
import json
from src.index import ROOT, search
from src.sparse import Sparse
from src.ranking import fuse, ids, clauses

DATA=ROOT/".local/course/datas"
WEIGHTS = (0, 0.125, 0.25, 0.5, 1)


def main():
    engine = Sparse()
    predictions = {}
    for row in map(json.loads,(DATA/"train.jsonl").read_text().splitlines()):
        q = row["question"]
        whole,_ = search(q)
        blocks = engine.best(engine.scores(q))
        parts = [engine.best(engine.scores(c)) for c in clauses(q)]
        runs = {}
        for full in WEIGHTS:
            for sub in WEIGHTS:
                routes = [(1,blocks)] + ([(full,whole)] if full else [])
                if sub and parts:
                    routes.extend((sub/len(parts),p) for p in parts)
                runs[f"{full}/{sub}"] = ids(fuse(routes,10))
        predictions[row["id"]] = runs
    labels = list(map(json.loads,(DATA/"train_labels.jsonl").read_text().splitlines()))
    assert len(predictions) == len(labels) == 100
    measures = {}
    for label in labels:
        gold = set(label["gold_doc_ids"])
        ev = set(label["evidence_doc_ids"])
        for key, docs in predictions[label["id"]].items():
            scores = measures.setdefault(key,Counter())
            for k in (1,5,10):
                scores[f"hit{k}"] += int(bool(gold.intersection(docs[:k])))
            scores["recall"] += len(ev.intersection(docs))/len(ev)/100
    ordered = sorted(measures,key=lambda k:(measures[k]["hit10"],measures[k]["recall"]),reverse=True)
    report={k:measures[k] for k in ordered}
    print(json.dumps(report,indent=2))
    (ROOT/"output/train_fusion.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
