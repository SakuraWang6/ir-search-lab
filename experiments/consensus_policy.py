"""Conservative graph + policy consensus. CPU replay on dev, no test access.

Run python -m experiments.consensus_policy after fusion_graph, bridge, the
original A1/P3 runs and experiments.one_search --model positive. Only the first
A1 reformulation is used. The generated queries used Q2 snippets (A1) or the
question alone (positive), never the new graph rankings.

The three prespecified rules vary which two votes count. Both rewrites use
the same BM25 index, so their agreement is not independent evidence. A vote
can change only rank ten and only when the challenger is in the anchor top 50.
"""
import json

from .policy_recovery import OUT, compare, labels_for, read_run, rows

RULES = ("two_rewrites", "rewrite_plus_p3", "any_two")


def consensus(anchor, old, positive, p3, rule):
    """Use RRF with k=10, the target cutoff, and at most half a vote in total."""
    if rule not in RULES:
        raise ValueError("Unknown consensus rule")
    if len(anchor) < 10 or len(set(anchor)) != len(anchor):
        raise ValueError("Need a distinct anchor ranking of at least ten IDs")
    votes = [{d: 1 / (10 + i) for i, d in enumerate(ids[:10], 1)}
             for ids in (old, positive, p3)]

    def score(index):
        a, b, c = (v.get(anchor[index], 0) for v in votes)
        if rule == "two_rewrites":
            pair = a, b
        elif rule == "rewrite_plus_p3":
            pair = max(a, b), c
        else:
            pair = sorted((a, b, c), reverse=True)[:2]
        bonus = sum(pair) / 4 if all(pair) else 0
        return 1 / (11 + index) + bonus

    # max() is stable, so the original incumbent wins on equal scores.
    best = max(range(9, min(50, len(anchor))), key=score)
    return anchor[:9] + [anchor[best]]


def predictions(anchors, old, positive, p3):
    if not anchors or any(d.keys() != anchors.keys() for d in (old, positive, p3)):
        raise ValueError("Incomplete or mismatched dev runs")
    return {rule: {q: consensus(a, old[q], positive[q], p3[q], rule)
                   for q, a in anchors.items()} for rule in RULES}


def main():
    graph = json.loads((OUT / "fusion_graph.json").read_text())
    if graph["selected"] != "pair_30":
        raise ValueError("Expected the pair_30 graph snapshot")
    bridge = json.loads((OUT / "bridge.json").read_text())["predictions"]
    anchors = {"pair_30": graph["predictions"], "bridge_gold": {q: v["gold"] for q, v in bridge.items()}}
    _, _, searches, _ = read_run("dev", "a1")
    old = {q: x[0] if x else [] for q, x in searches.items()}
    p3 = read_run("dev", "p3")[0]
    records = rows(OUT / "one_search_positive/expansions.jsonl")
    digest = json.loads((OUT / "positive_search_fit/summary.json").read_text())["sha256"]
    if len(records) != 50 or any(r["mode"] != "positive" or r["adapter_sha256"] != digest for r in records):
        raise ValueError("Invalid positive adapter or run size")
    positive = {r["id"]: [h["doc_id"] for h in r["hits"]] for r in records}
    runs = {name: predictions(a, old, positive, p3) for name, a in anchors.items()}

    labels = labels_for("dev", p3)
    report = {}
    for name, variants in runs.items():
        base = {q: a[:10] for q, a in anchors[name].items()}
        report[name] = {"untouched": compare(base, base, labels)}
        for rule, result in variants.items():
            scores = compare(base, result, labels)
            changed = {q: {"out": base[q][-1], "in": d[-1]} for q, d in result.items() if d != base[q]}
            report[name][rule] = dict(scores, changes=changed)
            print(name, rule, scores, "changed", len(changed))
    result = dict(scope="Exploratory paired dev ranking only. Same frozen signals, no new generation.",
                  metrics=report, predictions=runs)
    (OUT / "consensus_policy.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
