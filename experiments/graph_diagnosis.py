"""Audit bridge_gold on dev, including full pool replay and paired P3 outcomes.

Run python -m experiments.graph_diagnosis after training and validating both runs.
Use --traces-only without a trusted local bridge.joblib and matching feature caches.
All intervals are descriptive because validation was used to compare variants.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "output/dev_bridge_gold"
P3 = ROOT / "output/dev_p3"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def keyed(records):
    result = {r["id"]: r for r in records}
    if len(result) != len(records) or len(result) != 50:
        raise ValueError("Expected exactly 50 unique validation queries")
    return result


def rank(docs, gold):
    return next((n for n, d in enumerate(docs, 1) if d in gold), None)


def wilson(hits, n):
    z = NormalDist().inv_cdf(.975)
    p = hits/n
    centre = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [centre - half, centre + half]


def paired_p(gain, loss):
    n = gain + loss
    return min(1., 2*sum(math.comb(n, i) for i in range(min(gain, loss)+1))/2**n)


def replay():
    """Recompute full ranks. Do not infer absence from a truncated trace."""
    import joblib
    import numpy as np
    from experiments.bridge import Bridge, dataset

    features = Bridge()
    models, selected = joblib.load(ROOT / "output/bridge.joblib")
    rankings = {}
    for qid, x, pool, *_ in dataset(features, "dev"):
        # The gold variant uses just the first classifier, fitted on train.
        scores = models[0].predict_proba(x)[:, 1]
        order = np.argsort(-scores, kind="stable")
        rankings[qid] = features.docs[pool[order]].tolist()
    return rankings, selected


def run(folder, expected):
    info = json.loads((folder / "run_info.json").read_text())
    if info["split"] != "dev" or info["method"] != expected:
        raise ValueError(f"Wrong validation run in {folder}")
    with (folder / "per_query.csv").open(newline="") as source:
        official = keyed(list(csv.DictReader(source)))
    return keyed(rows(folder / "results.jsonl")), official


def audit(traces_only=False):
    graph, official = run(GRAPH, "ir-graph-bridge_gold")
    p3, baseline = run(P3, "ir-lab-p3-v2")
    labels = keyed(rows(ROOT / ".local/course/datas/dev_labels.jsonl"))
    full, selected = (None, None) if traces_only else replay()
    sources = [graph, official, p3, baseline] + ([] if full is None else [full])
    if any(set(source) != set(labels) for source in sources):
        raise ValueError("Validation IDs disagree")

    details = []
    for qid, label in labels.items():
        gold = set(label["gold_doc_ids"])
        evidence = set(label["evidence_doc_ids"])
        for data, metrics in ((graph, official), (p3, baseline)):
            docs = data[qid]["doc_ids"]
            if len(set(docs)) != len(docs) or len(docs) != 10:
                raise ValueError(f"{qid}: malformed top ten")
            for k in (1, 5, 10):
                if bool(gold.intersection(docs[:k])) != bool(int(metrics[qid][f"gold_hit_at_{k}"])):
                    raise ValueError(f"{qid}: hit disagreement at {k}")
            recall = len(evidence.intersection(docs))/len(evidence)
            if not math.isclose(recall, float(metrics[qid]["evidence_recall_at_10"]), abs_tol=1e-6):
                raise ValueError(f"{qid}: evidence recall disagreement")

        trace = rows(GRAPH / "traces" / f"{qid}.jsonl")
        stages = [e for e in trace if e["tool"] == "graph_ranking"]
        if len(stages) != 1 or any(event["id"] != qid for event in trace):
            raise ValueError(f"{qid}: trace mismatch")
        event = stages[0]
        top = event["doc_ids"]
        if len(set(top)) != 100 or len(top) != 100 or top[:10] != graph[qid]["doc_ids"]:
            raise ValueError(f"{qid}: logged ranking disagreement")
        docs = top if traces_only else full[qid]
        if not traces_only and (docs[:100] != top or len(docs) != event["arguments"]["pool"]):
            raise ValueError(f"{qid}: cached feature replay disagrees with live ranking")

        pos, old = rank(docs, gold), rank(p3[qid]["doc_ids"], gold)
        win = pos is not None and pos <= 10
        change = ("retained" if old else "gained") if win else ("lost" if old else "missed_both")
        if pos is None:
            band = "outside_logged_100" if traces_only else "absent_from_pool"
        else:
            band = next(key for cutoff, key in [(10, "hit"), (20, "11_20"), (50, "21_50"),
                                                (100, "51_100"), (len(docs), "over_100")] if pos <= cutoff)
        details.append(dict(id=qid, p3_rank_at_10=old, graph_rank=pos, band=band, paired=change,
                            gold_count=len(gold), supporting_top10=len((evidence-gold).intersection(top[:10]))))

    n = len(details)
    pairs = Counter(r["paired"] for r in details)
    bands = Counter(r["band"] for r in details)
    hits = bands["hit"]
    required = math.ceil(n*.85)
    return dict(split="dev", queries=n, full_replay=not traces_only, train_cv_choice=selected,
                evaluated_variant="gold", hits=hits, hit_rate=hits/n, target_hits=required,
                net_hits_needed=required-hits, bands=bands, paired=pairs,
                wilson_95=wilson(hits, n), exact_mcnemar_p=paired_p(pairs["gained"], pairs["lost"]),
                caution="Descriptive only. Multiple variants were compared on this same validation set.",
                details=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-only", action="store_true")
    print(json.dumps(audit(parser.parse_args().traces_only), indent=2))
