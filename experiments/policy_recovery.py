"""Replay only ranking decisions from fixed train/dev traces, without running an LLM.

Run python -m experiments.policy_recovery after train_teacher and dev_a0/a1/p3.
The controller always saw Q2 snippets. P3 is only a downstream ranking anchor.
This exploratory replay does not regenerate answer strings, quotes, or latency.
"""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
DATA = ROOT / ".local/course/datas"


def rerank(anchor, expansions, quota):
    """Protect the anchor prefix, interleave expansion lists, backfill duplicates."""
    if len(set(anchor)) != 10 or len(anchor) != 10 or not 0 <= quota <= 5:
        raise ValueError("Require ten distinct anchor IDs and a quota in [0,5]")
    # All logged lists have 50 hits. Uneven short lists can occur with other indexes.
    from itertools import zip_longest
    pooled = dict.fromkeys(d for group in zip_longest(*expansions) for d in group if d is not None)
    return list(dict.fromkeys(anchor[:10-quota] + list(pooled)[:quota] + anchor))[:10]


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def read_run(split, name):
    folder = OUT / f"{split}_{name}"
    info = json.loads((folder / "run_info.json").read_text())
    if info["split"] != split or info["method"] != f"ir-lab-{name}-v2":
        raise ValueError(f"Mismatched metadata in {folder}")
    records = rows(folder / "results.jsonl")
    qids = {r["id"] for r in rows(DATA / f"{split}.jsonl")}
    if len(records) != len(qids) or {r["id"] for r in records} != qids:
        raise ValueError(f"Incomplete run in {folder}")
    final, initial, searches = {}, {}, {}
    actions = Counter()
    for r in records:
        q = r["id"]
        final[q] = r["doc_ids"]
        if name == "p3":
            continue
        episode = json.loads((folder / "episodes" / f"{q}.json").read_text())
        trace = rows(folder / "traces" / f"{q}.jsonl")
        if episode["id"] != q or episode["final"] != final[q] or any(t["id"] != q for t in trace):
            raise ValueError(f"Episode, ranking, or trace mismatch for {q}")
        initial[q] = episode["initial"]
        searches[q] = [t["doc_ids"] for t in trace if t["tool"] == "expansion_bm25"]
        steps = episode["steps"]
        for i, step in enumerate(steps):
            action = step.get("action", "invalid")
            actions[f"turn_{i+1}_{action}"] += 1
            if step.get("duplicate"):
                actions[f"repeated_{action}"] += 1
        if len(searches[q]) != sum(s.get("action") == "search" and not s["duplicate"] for s in steps):
            raise ValueError(f"Missing expansion records for {q}")
    return final, initial, searches, actions


def labels_for(split, qids):
    data = rows(DATA / f"{split}_labels.jsonl")
    if len(data) != len(qids) or {r["id"] for r in data} != set(qids):
        raise ValueError("Label coverage mismatch")
    return {r["id"]: r for r in data}


def first_gold(docs, label):
    gold = set(label["gold_doc_ids"])
    return next((i for i, d in enumerate(docs, 1) if d in gold), None)


def compare(base, new, labels):
    if base.keys() != new.keys() or new.keys() != labels.keys():
        raise ValueError("Mismatched evaluation sets")
    gained, lost, ranks, recalls = {}, {}, [], []
    for q, docs in new.items():
        if len(docs) != 10 or len(set(docs)) != 10:
            raise ValueError("Expected ten distinct predictions")
        old = first_gold(base[q], labels[q])
        rank = first_gold(docs, labels[q])
        ranks.append(rank)
        evidence = set(labels[q]["evidence_doc_ids"])
        recalls.append(len(evidence.intersection(docs)) / len(evidence))
        if old and not rank:
            lost[q] = old
        if rank and not old:
            gained[q] = rank
    return dict(queries=len(ranks), hits=sum(bool(r) for r in ranks),
                evidence_recall_at_10=mean(recalls), gained_at_rank=gained, lost_from_rank=lost)


def calibrate():
    _, anchors, expansions, _ = read_run("train", "teacher")
    predictions = {k: {q: rerank(a, expansions[q], k) for q, a in anchors.items()} for k in range(6)}
    labels = labels_for("train", anchors)
    grid = {k: compare(anchors, docs, labels) for k, docs in predictions.items()}
    quota = max(grid, key=lambda k: (grid[k]["hits"], -k))
    return quota, grid


def main():
    quota, grid = calibrate()
    a0, initial, x0, acts0 = read_run("dev", "a0")
    a1, other, x1, acts1 = read_run("dev", "a1")
    p3, _, _, _ = read_run("dev", "p3")
    if initial != other or initial != a0 or any(x0.values()):
        raise ValueError("A0 must be the shared unexpanded Q2 control")
    predictions = {"original_a1": (a0, a1)}
    for name, base in (("q2", initial), ("p3", p3)):
        for method, expansions in (("a0", x0), ("a1", x1), ("a1_first_only", x1)):
            docs = {q: rerank(b, expansions[q][:1] if method.endswith("only") else expansions[q], quota)
                    for q, b in base.items()}
            predictions[f"{name}_{method}"] = base, docs
    labels = labels_for("dev", a0)
    scores = {name: compare(base, new, labels) for name, (base, new) in predictions.items()}
    report = dict(scope="exploratory dev ranking replay only; Q2 prompts, no new inference or test",
                  train_teacher_q2_grid=grid, selected_quota=quota, actions={"a0": acts0, "a1": acts1},
                  dev=scores)
    (OUT / "policy_recovery.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"quota": quota, "actions": report["actions"], "dev": scores}, indent=2))


if __name__ == "__main__":
    main()
