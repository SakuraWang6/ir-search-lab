"""Offline report from checked full dev runs. No question, answer or passage text is exported.

    python3 experiments/compare_runs.py output/dev_baseline output/dev_reader
"""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import re
from statistics import mean
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / ".local/course/datas/dev_labels.jsonl"


def lines(path):
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def by_id(records, expected=None):
    rows = {}
    for row in records:
        key = row["id"]
        if key in rows:
            raise ValueError(f"Duplicate ID {key}")
        rows[key] = row
    if len(rows) != 50 or (expected is not None and rows.keys() != expected.keys()):
        raise ValueError("Expected the same 50 dev IDs in every file")
    return rows


def normalize(value):
    # Match the official answer EM convention, independently of its implementation.
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split()).strip('"“”')


def literal_span(value, passage):
    """A lexical diagnostic only. Do not count 7% inside 7.7% or 9 inside 1990."""
    answer = normalize(value)
    if not answer:
        return False
    left = r"(?<!\w)" + (r"(?<!\d[.,])(?<![+−-])" if answer[0].isdigit() else "")
    right = r"(?!\w)" + (r"(?![.,]\d)(?!%)" if answer[-1].isdigit() else "")
    return bool(re.search(left + re.escape(answer) + right, normalize(passage)))


def tool_statistics(trace):
    seen = set()
    stats = Counter()
    for event in trace:
        stats["events"] += 1
        if event["event_type"] != "model_tool":
            continue
        stats["calls"] += 1
        name = event["tool"]
        kind = name if name in ("search", "read") else "other"
        stats[kind] += 1
        stats["errors"] += int(bool(event.get("error")))
        key = (name, json.dumps(event["arguments"], sort_keys=True))
        if key in seen:
            stats["repeats"] += 1
        seen.add(key)
    return stats


def detail(run, result, row, label):
    qid = result["id"]
    trace = list(lines(run / "traces" / f"{qid}.jsonl"))
    tools = tool_statistics(trace)
    usage = result["usage"]
    ids = result["doc_ids"]
    quotes = result["evidence"]
    gold = set(label["gold_doc_ids"])
    evidence = set(label["evidence_doc_ids"])
    answer = result["answer"]
    rank = next((i for i, doc in enumerate(ids, 1) if doc in gold), None)
    exact = bool(answer.strip()) and normalize(answer) == normalize(label["answer"])
    metrics = {f"gold_hit_at_{k}": int(rank is not None and rank <= k) for k in (1, 5, 10)}
    metrics.update(answer_em=int(exact),
                   evidence_recall_at_10=len(evidence.intersection(ids[:10])) / len(evidence),
                   elapsed_seconds=usage["elapsed_seconds"],
                   tool_calls=tools["calls"], trace_events=tools["events"])
    if (row["status"] != result["status"] or usage["tool_calls"] != tools["calls"]
            or usage["trace_events"] != tools["events"]
            or any(not math.isclose(float(row[k]), v, abs_tol=1e-10) for k, v in metrics.items())):
        raise ValueError(f"{run.name}: inconsistent CSV, result or trace for ID {qid}")

    gold_quotes = [q for q in quotes if q["doc_id"] in gold]
    contains = any(literal_span(label["answer"], q["text"]) for q in quotes)
    gold_contains = any(literal_span(label["answer"], q["text"]) for q in gold_quotes)
    flags = {
        "hit10": bool(metrics["gold_hit_at_10"]),
        "miss10": not metrics["gold_hit_at_10"],
        "quoted_gold": bool(gold_quotes),
        "quoted_evidence": any(q["doc_id"] in evidence for q in quotes),
        "reference_in_any_quote": contains,
        "reference_in_gold_quote": gold_contains,
        "hit_but_gold_not_quoted": bool(rank and not gold_quotes),
        "gold_quoted_without_reference": bool(gold_quotes and not gold_contains),
        "reference_quoted_but_abstained": contains and result["status"] == "no_answer",
        "exact": exact,
        "answered_non_exact": bool(answer.strip()) and not exact,
        "prediction_in_quote": any(literal_span(answer, q["text"]) for q in quotes),
        "repeated_tool": bool(tools["repeats"]),
        "tool_error": bool(tools["errors"]),
        "incomplete_tool_count": not usage["tool_calls_complete"],
    }
    return dict(flags=flags, status=result["status"], metrics=metrics, rank=rank,
                usage=usage, tools=tools, ids=ids, quotes=quotes)


def analyze(run, labels):
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    if info["split"] != "dev" or info["mode"] != "coursework":
        raise ValueError("Only official-format coursework dev runs are supported")
    results = by_id(lines(run / "results.jsonl"), labels)
    with (run / "per_query.csv").open(encoding="utf-8", newline="") as f:
        csv_rows = by_id(csv.DictReader(f), labels)
    return {qid: detail(run, results[qid], csv_rows[qid], label) for qid, label in labels.items()}


def summarize(rows):
    values = list(rows.values())
    averages = {k: mean(v["metrics"][k] for v in values) for k in values[0]["metrics"]}
    times = sorted(v["metrics"]["elapsed_seconds"] for v in values)
    counts = Counter(events=0, calls=0, search=0, read=0, other=0, errors=0, repeats=0)
    for v in values:
        counts.update(v["tools"])
    counts["repeat_rate"] = counts["repeats"] / counts["calls"] if counts["calls"] else None
    tokens = {}
    for field in ("model_input_tokens", "model_output_tokens"):
        known = [v["usage"][field] for v in values if v["usage"][field] is not None]
        tokens[field] = {"known_sum": sum(known) if known else None,
                         "unknown_queries": len(values) - len(known)}
    cases = {k: [qid for qid, v in rows.items() if v["flags"][k]] for k in values[0]["flags"]}
    return {
        "queries": len(rows), "status": Counter(v["status"] for v in values),
        "mean": averages, "p95_seconds": times[math.ceil(.95 * len(times)) - 1],
        "total_query_seconds": sum(times), "tokens": tokens, "trace_totals": counts,
        "counts": {k: len(ids) for k, ids in cases.items()}, "case_ids": cases,
    }


def paired(a, b):
    groups = {k: [] for k in ("gained", "lost", "both_hit", "both_miss")}
    changed = defaultdict(list)
    for qid, before in a.items():
        after = b[qid]
        prev, curr = before["rank"], after["rank"]
        if prev and curr:
            groups["both_hit"].append(qid)
            if prev != curr:
                changed["rank_improved" if curr < prev else "rank_worsened"].append(qid)
        elif prev or curr:
            groups["gained" if curr else "lost"].append(qid)
        else:
            groups["both_miss"].append(qid)
        for key in ("ids", "quotes", "status"):
            if before[key] != after[key]:
                changed[key + "_changed"].append(qid)
        for key in ("exact", "quoted_gold", "reference_in_gold_quote", "answered_non_exact"):
            if before["flags"][key] != after["flags"][key]:
                changed[key + ("_gained" if after["flags"][key] else "_lost")].append(qid)
    delta = {k: mean(b[q]["metrics"][k] - a[q]["metrics"][k] for q in a)
             for k in next(iter(a.values()))["metrics"]}
    return {"hit10_counts": {k: len(v) for k, v in groups.items()}, "hit10_ids": groups,
            "changes": changed, "mean_delta_after_minus_before": delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, help="New JSON file (default stdout)")
    args = parser.parse_args()
    if len({p.name for p in args.runs}) != len(args.runs):
        parser.error("Run directory names must be distinct")
    labels = by_id(lines(LABELS))
    runs = {p.name: analyze(p, labels) for p in args.runs}
    report = {
        "split": "dev",
        "notes": [
            "Literal span checks use normalized text and token boundaries, not semantic support.",
            "Non-exact responses may include aliases. Review case IDs before drawing conclusions.",
            "Repeated tools have identical names and arguments within one question.",
            "P95 is the nearest rank. Elapsed time excludes offline indexing and training.",
        ],
        "runs": {name: summarize(rows) for name, rows in runs.items()},
        "pairs": [dict(before=a, after=b, **paired(runs[a], runs[b]))
                  for a, b in combinations(runs, 2)],
    }
    output = json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
