"""Offline teacher-data selection, restricted to original course train IDs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from src.index import ROOT, tokenize
from src.inference import compact
from src.policy import parse

COURSE = ROOT / ".local/course"
sys.path.insert(0,str(COURSE))
from ir2026 import read_jsonl, normalize_answer, write_jsonl


def examples(episode, label, subset, reasons):
    """Prefer newly observed evidence. Track exploration-only weak targets separately."""
    initial = set(episode["initial"][:4])
    seen = set(initial)
    gold = set(label["gold_doc_ids"])
    relevant = gold | set(label["evidence_doc_ids"])
    for i, step in enumerate(episode["steps"]):
        parsed = parse(step["raw"],seen,final=i==2)
        if not parsed or not step["valid"]:
            reasons["invalid"] += 1
            continue
        name, value = parsed
        returned = set(step.get("returned", []))
        fresh = returned - seen
        seen.update(returned)
        if step.get("duplicate"):
            reasons["duplicate"] += 1
            continue
        if name == "finish":
            if not episode["answer"] or normalize_answer(value)!=normalize_answer(label["answer"]):
                reasons["unverified_finish"] += 1
                continue
            if not gold.intersection(episode["final"]):
                reasons["finish_without_gold"] += 1
                continue
            tier = "correct_finish"
        elif name == "read":
            if value not in relevant or not step["observation"].get("text"):
                reasons["unverified_read"] += 1
                continue
            tier = "read_labeled"
        elif fresh & gold:
            tier = "new_gold"
        elif fresh & relevant:
            tier = "new_evidence"
        elif i == 0 and len(fresh)>=3 and 2<=len(tokenize(value))<=16:
            tier = "exploration_only"
        else:
            reasons["no_new_evidence"] += 1
            continue
        reasons[tier] += 1
        yield {"id":episode["id"],"turn":i,"action":name,"tier":tier,"split":subset,
               "messages":step["messages"]+[{"role":"assistant","content":step["raw"]}]}


def curate(folder, output):
    meta = json.loads((folder/"run_info.json").read_text())
    if meta["split"]!="train" or meta["method"]!="ir-lab-teacher-v2" or meta["mode"]!="coursework":
        raise ValueError("Expected a full train-only teacher run")
    labels = {r["id"]:r for r in read_jsonl(COURSE/"datas/train_labels.jsonl")}
    order = sorted(labels)
    random.Random(2026).shuffle(order)
    rows = read_jsonl(folder/"results.jsonl")
    if len(rows)!=100 or {r["id"] for r in rows}!=set(order):
        raise ValueError("Incomplete teacher collection")
    counters = {"train":Counter(),"valid":Counter()}
    stats = {"raw_episodes":len(rows), "actions":0, "missing_episodes":0, "groups":{}}
    output.mkdir(parents=True,exist_ok=False)
    for split, qids in (("train",order[:90]),("valid",order[90:])):
        selected = []
        for qid in qids:
            path = folder/"episodes"/(qid+".json")
            if not path.exists():
                stats["missing_episodes"]+=1
                continue
            episode=json.loads(path.read_text())
            if episode["id"]!=qid:
                raise ValueError("Wrong trajectory ID")
            stats["actions"]+=len(episode["steps"])
            selected.extend(examples(episode, labels[qid], split, counters[split]))
        # Keep weak exploration targets only for IDs lacking any stronger signal.
        strong = {r["id"] for r in selected if r["tier"]!="exploration_only"}
        usable = [r for r in selected if r["tier"]!="exploration_only" or r["id"] not in strong]
        write_jsonl(output/(split+".jsonl"), usable)
        stats["groups"][split] = dict(questions=len(qids), retained_questions=len({r["id"] for r in usable}),
            targets=len(usable), actions=Counter(r["action"] for r in usable),
            tiers=Counter(r["tier"] for r in usable), decisions_before_dedup=counters[split])
    (output/"summary.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    curate(args.folder,args.output)
