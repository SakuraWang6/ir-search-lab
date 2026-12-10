"""One-shot dev retrieval ablation. Save raw searches before scoring any predictions.

From the repository root, after train_teacher, dev_a0, dev_a1 and dev_p3:
export HF_HUB_OFFLINE=1
.venv/bin/python -m training.one_search
.venv/bin/python -m training.fit_policy output/one_search_data output/one_search_fit --epochs 2
.venv/bin/python -m experiments.one_search --model tuned
.venv/bin/python -m experiments.one_search --model base
.venv/bin/python -m experiments.one_search --score

Follow-up ablation after STOP collapse:
.venv/bin/python -m training.positive_search
.venv/bin/python -m training.fit_policy output/positive_search_data output/positive_search_fit --epochs 2
.venv/bin/python -m experiments.one_search --model positive
.venv/bin/python -m experiments.one_search --score-positive

This is an exploratory dev ranking experiment. The validation loss for the
positive-only model covers just six held-out searches, so it cannot be compared
directly to the ten-example held-out loss of the mixed model. Look at paired
dev results for the same prompt and ranking rule. No answers or quotes are made.
"""
import argparse
from collections import Counter
import hashlib
import json
import time

from src.inference import Generator, compact
from src.sparse import Sparse
from training.one_search import DATA, OUT, prompt, read
from .policy_recovery import compare, labels_for, read_run, rerank

FITS = {"tuned": OUT / "one_search_fit", "positive": OUT / "positive_search_fit"}
QUOTA = 4


def search_query(raw):
    query = raw.strip().strip('"').strip()
    if not query or len(query) > 180 or "\n" in query:
        return None
    if query.casefold().rstrip(".!") == "stop":
        return ""
    return query


class Usage:
    def __init__(self):
        self.input_tokens = self.output_tokens = 0

    def stage(self, name, args, output, docs, start):
        self.generation_seconds = time.monotonic() - start


def generate(mode):
    folder = OUT / f"one_search_{mode}"
    adapter = None
    digest = None
    if mode in FITS:
        fit = FITS[mode]
        adapter = str(fit / "adapter")
        digest = hashlib.sha256((fit / "adapter/adapters.safetensors").read_bytes()).hexdigest()
        if digest != json.loads((fit / "summary.json").read_text())["sha256"]:
            raise ValueError("Adapter hash differs from the chosen checkpoint")
    model = Generator("model", adapter)
    sparse = Sparse()
    folder.mkdir(exist_ok=False)
    with (folder / "expansions.jsonl").open("x") as f:
        for i, row in enumerate(read(DATA / "dev.jsonl"), 1):
            log = Usage()
            start = time.monotonic()
            raw = model.ask(prompt(row["question"]), 36, log)
            query = search_query(raw)
            hits = sparse.best(sparse.scores(query), 50) if query else []
            record = dict(id=row["id"], mode=mode, adapter_sha256=digest,
                          raw=raw, query=query, hits=hits, elapsed=time.monotonic()-start, **vars(log))
            f.write(compact(record)+"\n")
            f.flush()
            if i % 10 == 0:
                print(mode, i, flush=True)


def score(positive=False):
    a0, q2, _, _ = read_run("dev", "a0")
    a1, _, x1, _ = read_run("dev", "a1")
    p3, _, _, _ = read_run("dev", "p3")
    predictions = {"original_a0": (q2, a0), "original_a1": (q2, a1)}
    stats = {}
    expansions = {"old_a1": x1}
    modes = ("base", "tuned", "positive") if positive else ("base", "tuned")
    for mode in modes:
        records = read(OUT / f"one_search_{mode}/expansions.jsonl")
        if len(records) != 50 or {r["id"] for r in records} != set(q2):
            raise ValueError("Expected all fifty dev queries")
        if any(r["mode"] != mode or search_query(r["raw"]) != r["query"] for r in records):
            raise ValueError("Mismatched expansion records")
        expansions[mode] = {r["id"]: [[h["doc_id"] for h in r["hits"]]] for r in records}
        stats[mode] = dict(actions=Counter("invalid" if r["query"] is None else
                                          "search" if r["query"] else "stop" for r in records),
                           seconds=sum(r["elapsed"] for r in records),
                           input_tokens=sum(r["input_tokens"] for r in records),
                           output_tokens=sum(r["output_tokens"] for r in records))
    for name, anchor in (("q2", q2), ("p3", p3)):
        for mode, x in expansions.items():
            docs = {q: rerank(b, x[q], QUOTA) for q, b in anchor.items()}
            predictions[f"{name}_{mode}"] = (anchor, docs)
    labels = labels_for("dev", q2)
    scores = {name: compare(old, new, labels) for name, (old, new) in predictions.items()}
    for name in ("q2", "p3"):
        for mode in modes[1:]:
            scores[f"{name}_{mode}_vs_base"] = compare(predictions[f"{name}_base"][1],
                                                       predictions[f"{name}_{mode}"][1], labels)
    report = dict(scope="dev ranking only", fixed_quota=QUOTA, usage=stats, metrics=scores)
    filename = "positive_search_comparison.json" if positive else "one_search_comparison.json"
    (OUT / filename).write_text(json.dumps(report, indent=2)+"\n")
    print(stats)
    for name, m in scores.items():
        print(name, m["hits"], round(m["evidence_recall_at_10"], 5),
              "gained", len(m["gained_at_rank"]), "lost", len(m["lost_from_rank"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", choices=["base", "tuned", "positive"])
    group.add_argument("--score", action="store_true")
    group.add_argument("--score-positive", action="store_true")
    args = parser.parse_args()
    if args.score or args.score_positive:
        score(args.score_positive)
    else:
        generate(args.model)
