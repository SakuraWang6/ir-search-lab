"""Measure candidate ceilings on frozen runs, separately from inference."""
import json
from pathlib import Path
import argparse
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT/".local/course"
sys.path.insert(0, str(COURSE))
from ir2026 import read_jsonl


def compute(folder):
    info = json.loads((folder/"run_info.json").read_text())
    if info["split"] != "dev":
        raise ValueError("Candidate diagnosis is restricted to dev")
    labels = {r["id"]:set(r["gold_doc_ids"]) for r in read_jsonl(COURSE/"datas/dev_labels.jsonl")}
    rows = read_jsonl(folder/"results.jsonl")
    if len(rows)!=50 or {r["id"] for r in rows}!=set(labels):
        raise ValueError("Require all 50 validation questions")
    counts = Counter()
    by_question = {}
    for r in rows:
        gold = labels[r["id"]]
        events = read_jsonl(folder/"traces"/(r["id"]+".jsonl"))
        gold_ranks = {}
        for event in events:
            if event["tool"] not in ("full_bm25","passage_bm25","clause_bm25","bge","candidates","cross_encoder"):
                continue
            rank = next((i for i,d in enumerate(event["doc_ids"],1) if d in gold),101)
            name = event["tool"]
            gold_ranks[name] = min(rank, gold_ranks.get(name,101))
        gold_ranks["final"] = next((i for i,d in enumerate(r["doc_ids"],1) if d in gold),101)
        by_question[r["id"]] = gold_ranks
        for name,rank in gold_ranks.items():
            for k in (10,50,100):
                if name=="final" and k!=10 or name=="cross_encoder" and k>50:
                    continue
                counts[f"{name}@{k}"] += int(rank<=k)
    return {"method":info["method"], "counts":counts,"ranks_absent_is_101":by_question}


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs",nargs="+",type=Path)
    ap.add_argument("--save",type=Path)
    args = ap.parse_args()
    runs=[compute(d) for d in args.dirs]
    for result in runs:
        print(result["method"],result["counts"])
    if args.save:
        args.save.write_text(json.dumps(runs,indent=2))
