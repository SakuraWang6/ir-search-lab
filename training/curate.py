"""Offline teacher-data selection, restricted to original course train IDs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from src.index import ROOT, tokenize
from src.inference import compact
from src.policy import parse, INSTRUCTIONS, MAX_CALLS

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


def verify_history(question, row, episode, events):
    """Check the exact history and observations before making any targets."""
    if episode["final"] != row["doc_ids"] or episode["answer"] != row["answer"]:
        raise ValueError("Episode/result mismatch")
    steps = episode["steps"]
    generated = [e["output"]["raw"] for e in events if e["tool"]=="generate"]
    tools = [e for e in events if e["event_type"]=="model_tool"]
    if generated != [s["raw"] for s in steps] or not 1 <= len(steps) <= MAX_CALLS+1:
        raise ValueError("Missing or altered generation")
    prefix = "Question: " + question + "\nInitial candidates: "
    message = steps[0]["messages"][1]["content"]
    if not message.startswith(prefix):
        raise ValueError("Unexpected initial question")
    candidates = json.loads(message[len(prefix):])
    if [c["id"] for c in candidates] != episode["initial"][:4]:
        raise ValueError("Candidate mismatch")
    for c in candidates:
        doc=(COURSE/"corpus/docs"/(c["id"]+".txt")).read_text(encoding="utf8")
        if set(c)!={"id","snippet"} or not c["snippet"] or c["snippet"] not in doc:
            raise ValueError("Initial observation does not match corpus")
    history = [{"role":"system","content":INSTRUCTIONS},{"role":"user","content":message}]
    for i,step in enumerate(steps):
        if i == MAX_CALLS:
            history[-1]["content"] += '\nNo more tools. Return {"finish":"exact answer"} or {"finish":"UNKNOWN"}.'
        if step["messages"]!=history:
            raise ValueError("Teacher context diverges from recorded observations")
        if i < len(tools):
            event = tools[i]
            if (event["output"]!=step["observation"] or event["doc_ids"]!=step["returned"]
                    or event["tool"]!=step["action"]):
                raise ValueError("Unverified tool result")
            history += [{"role":"assistant","content":step["raw"]},
                        {"role":"user","content":"Tool observation: "+compact(event["output"])}]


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
    by_id = {r["id"]: r for r in rows}
    questions = {q["id"]:q["question"] for q in read_jsonl(COURSE/"datas/train.jsonl")}
    counters = {"train":Counter(),"valid":Counter()}
    stats = {"raw_episodes":len(rows), "actions":0, "missing_episodes":0, "groups":{}}
    output.mkdir(parents=True,exist_ok=False)
    for split, qids in (("train",order[:90]),("valid",order[90:])):
        selected = []
        for qid in qids:
            path = folder/"episodes"/(qid+".json")
            if by_id[qid]["status"] not in {"ok","no_answer"} or not path.exists():
                stats["missing_episodes"]+=1
                continue
            episode=json.loads(path.read_text())
            if episode["id"]!=qid:
                raise ValueError("Wrong trajectory ID")
            verify_history(questions[qid],by_id[qid],episode,read_jsonl(folder/"traces"/(qid+".jsonl")))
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
