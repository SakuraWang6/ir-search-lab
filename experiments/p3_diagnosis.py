"""Offline dev error analysis only. Never used by retrieval or model training.

Run from repository root with python -m experiments.p3_diagnosis.
All union counts are oracle ceilings for the logged candidate sets, not scores
that can be obtained by returning more than ten documents.
"""
from collections import Counter
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROUTES = ("passage_bm25", "clause_bm25", "bge")
DEPTHS = (1, 3, 5, 10, 20, 50, 100)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def first_hit(doc_ids, gold):
    return next((i for i, doc in enumerate(doc_ids, 1) if doc in gold), None)


def read_dev():
    run = ROOT / "output/dev_p3"
    info = json.loads((run / "run_info.json").read_text())
    if info["split"] != "dev" or info["method"] != "ir-lab-p3-v2":
        raise ValueError("Expected frozen P3 validation run")
    labels = rows(ROOT / ".local/course/datas/dev_labels.jsonl")
    results = rows(run / "results.jsonl")
    by_id = {r["id"]: r for r in labels}
    if not (len(labels) == len(results) == len(by_id) == 50 and
            {r["id"] for r in results} == set(by_id)):
        raise ValueError("Need exactly one result per validation question")
    for result in results:
        qid = result["id"]
        gold = set(by_id[qid]["gold_doc_ids"])
        supporting = set(by_id[qid]["evidence_doc_ids"]) - gold
        events = rows(run / "traces" / f"{qid}.jsonl")
        streams = {name: [e["doc_ids"] for e in events if e["tool"] == name]
                   for name in (*ROUTES, "candidates")}
        if any(len(streams[k]) != 1 for k in ("candidates", "passage_bm25", "bge")):
            raise ValueError(f"{qid}: missing/duplicate P3 stage")
        pool = streams.pop("candidates")[0]
        if pool[:10] != result["doc_ids"] or len(pool) != 100:
            raise ValueError(f"{qid}: final documents do not match P3 candidates")
        ranks = {}
        for name, lists in streams.items():
            if any(len(docs) != 100 for docs in lists):
                raise ValueError(f"{qid}: unexpected depth for {name}")
            hits = [first_hit(docs, gold) for docs in lists]
            ranks[name] = min((r for r in hits if r is not None), default=None)
        raw = min((r for r in ranks.values() if r is not None), default=None)
        fused = first_hit(pool, gold)
        if fused is not None and raw is None:
            raise ValueError(f"{qid}: gold document has no logged source")
        if fused is not None:
            category = "hit" if fused <= 10 else "rank_11_100"
        else:
            category = "lost_in_fusion" if raw is not None else "missing_from_all_routes"
        yield {"id": qid, "category": category, "gold_count": len(gold),
               "fused": fused, "best_route": raw, "route_ranks": ranks,
               "support_only_in_top10": len(supporting.intersection(pool[:10])),
               "support_only_in_top100": len(supporting.intersection(pool))}


def summarize(records):
    misses = [r for r in records if r["category"] != "hit"]
    ceilings = {key: {k: sum(r[key] is not None and r[key] <= k for r in records)
                      for k in DEPTHS} for key in ("fused", "best_route")}
    group = {}
    for n in sorted({r["gold_count"] for r in records}):
        subset = [r for r in records if r["gold_count"] == n]
        group[n] = {"total": len(subset), "hit": sum(r["category"] == "hit" for r in subset)}
    return {
        "split": "dev", "queries": len(records),
        "categories": Counter(r["category"] for r in records),
        "oracle_question_counts_at_depth": ceilings,
        "misses_with_raw_top10_by_route_nonexclusive": {
            name: sum((r["route_ranks"][name] or 101) <= 10 for r in misses)
            for name in ROUTES},
        "misses_with_supporting_non_gold": {
            k: sum(r[f"support_only_in_top{k}"] > 0 for r in misses) for k in (10, 100)},
        "by_gold_count": group,
        "misses": misses,
    }


if __name__ == "__main__":
    print(json.dumps(summarize(list(read_dev())), indent=2))
