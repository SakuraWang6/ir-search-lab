"""Audit completed v2 runs independently, without importing or running the pipeline.

python3 tests/verify_experiments.py output/dev_reader --baseline output/dev_baseline
Add --report PATH for a new JSON file including per-query details. Run only on
full splits. Test audits never open questions, labels or evaluation reports;
they check output structure, not membership of the hidden set or relevance.
"""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import unicodedata

COURSE = Path(__file__).resolve().parents[1] / ".local/course"
LABEL_FIELDS = {"gold_doc_ids", "evidence_doc_ids", "gold_answer", "reference_answer", "labels"}
SCORED = {"train", "dev"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def indexed(records):
    result = {}
    for record in records:
        key = record["id"]
        require(isinstance(key, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", key), "invalid query ID")
        require(key not in result, f"duplicate query {key}")
        result[key] = record
    return result


def check_fields(value):
    """Look for leaked label fields, never search the text for answer strings."""
    if isinstance(value, dict):
        require(not LABEL_FIELDS.intersection(value), "label fields in inference artifacts")
        for child in value.values():
            check_fields(child)
    elif isinstance(value, list):
        for child in value:
            check_fields(child)


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def compact(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)


def distribution(values):
    known = sorted(x for x in values if x is not None)
    summary = {"known": len(known), "unknown": len(values) - len(known)}
    if known:
        summary.update(total=sum(known), mean=statistics.mean(known), median=statistics.median(known),
                       p95=known[math.ceil(len(known) * .95) - 1], maximum=known[-1])
    return summary


@lru_cache(maxsize=32)
def read_source(path, digest):
    data = (COURSE / "corpus" / path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, "source hash mismatch")
    return data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def source(docs, doc_id):
    doc = docs[doc_id]
    return read_source(doc["path"], doc["sha256"])


def check_trace(events, row, info, docs):
    usage, limits = row["usage"], info["limits"]
    require(type(usage["trace_events"]) is int and usage["trace_events"] == len(events), "trace count")
    seen, signatures = set(), set()
    calls = repeats = 0
    for seq, event in enumerate(events, 1):
        check_fields(event)
        kind, name = event["event_type"], event["tool"]
        args, output, ids = event["arguments"], event["output"], event["doc_ids"]
        require(event["id"] == row["id"] and type(event["seq"]) is int and event["seq"] == seq, "sequence")
        require(kind in {"retrieval", "model_tool"} and isinstance(name, str) and name.strip(), "event type/tool")
        require(isinstance(args, dict) and number(event["elapsed_ms"]), "arguments or duration")
        require(event["error"] is None or isinstance(event["error"], str), "invalid event error")
        require(not re.search(r"(train|dev|test)_labels\.jsonl", compact(args), re.I), "label file in tool arguments")
        require(isinstance(ids, list) and set(ids) <= docs.keys(), "event document IDs")
        require(type(event["output_chars"]) is int and event["output_chars"] == len(compact(output)), "output length")
        if kind == "model_tool":
            require(info["method_type"] == "agent", "model tool event in fixed pipeline")
            require(event["output_chars"] <= limits["max_tool_output_chars"], "tool observation budget")
            calls += 1
            signature = (name, compact(args))
            repeats += signature in signatures
            signatures.add(signature)
        seen.update(ids)
        # Known trace formats admit stronger checks than just membership in the corpus.
        if info["split"] != "test" and event["error"] is None and isinstance(output, dict):
            hits = output.get("hits", output.get("matches"))
            if isinstance(hits, list) and hits and all(isinstance(h, dict) and "doc_id" in h for h in hits):
                require({h["doc_id"] for h in hits} <= set(ids), "unlogged hit")
            if name == "select_windows":
                for span in output["selected"]:
                    start, text = span["start"], span["text"]
                    require(span["doc_id"] in ids and type(start) is int and start >= 0, "selected window")
                    require(source(docs, span["doc_id"])[start:start + len(text)] == text, "window offset")
    require(set(row["doc_ids"]) <= seen, "ranking contains documents absent from trace")
    require(type(usage["tool_calls"]) is int and usage["tool_calls"] == calls <= limits["max_tool_calls"],
            "model tool count or budget")
    return repeats


def check_row(run, row, info, docs):
    check_fields(row)
    status, ids, quotes, usage = row["status"], row["doc_ids"], row["evidence"], row["usage"]
    limits = info["limits"]
    require(status in {"ok", "no_answer", "timeout", "error", "budget_exceeded"}, "status")
    require(isinstance(row["answer"], str) and (status != "ok" or row["answer"].strip()), "answer")
    require(isinstance(ids, list) and len(set(ids)) == len(ids) <= limits["max_doc_ids"]
            and set(ids) <= docs.keys(), "invalid ranked documents")
    require(isinstance(quotes, list) and int(bool(ids)) <= len(quotes) <= limits["max_evidence_quotes"], "quotes")
    for quote in quotes:
        text, doc_id = quote["text"], quote["doc_id"]
        require(doc_id in ids and isinstance(text, str)
                and limits["min_quote_chars"] <= len(text) <= limits["max_quote_chars"], "quote bounds or ID")
        if info["split"] != "test":
            require(text in source(docs, doc_id), "quote not found verbatim")
    require(number(usage["elapsed_seconds"]) and usage["elapsed_seconds"] <= limits["max_seconds"] + 5,
            "elapsed time including process cleanup")
    require(type(usage.get("tool_calls_complete", True)) is bool, "tool statistics flag")
    for key in ("model_input_tokens", "model_output_tokens"):
        value = usage[key]
        if value is None:
            require(info["model"] or status in {"timeout", "error", "budget_exceeded"}, "no-model runs must record zero tokens")
            note = usage.get("token_notes")
            require(isinstance(note, str) and note.strip(), "missing token explanation")
        else:
            require(type(value) is int and value >= 0, "invalid token count")
            require(info["model"] or value == 0, "tokens with no model")
    return check_trace(rows(run / "traces" / (row["id"] + ".jsonl")), row, info, docs)


def inspect(run, docs):
    """Finish output checks before any scoring labels can be opened."""
    info = load(run / "run_info.json")
    check_fields(info)
    split, model = info["split"], info["model"]
    require(split in SCORED | {"test"}, "unknown split")
    config = load(COURSE / "configs/default.json")
    for key in ("protocol_version", "release", "limits"):
        require(info[key] == config[key], f"incorrect {key}")
    require(info["mode"] == "coursework" and info["method"].strip(), "not a formal run")
    require(not (info.get("agent_module") or "").startswith("examples.") and model != "offline-keyword-demo",
            "demo outputs")
    require(info["method_type"] in {"retrieval", "agent"}, "method type")
    require((model is None and info["method_type"] == "retrieval") or
            (isinstance(model, str) and model.strip()), "model identifier")
    predictions = indexed(rows(run / "results.jsonl"))
    count = load(COURSE / "DATA_MANIFEST.json")["split_counts"][split]
    require(len(predictions) == count and info.get("queries", count) == count, "wrong split size")
    if split in SCORED:
        questions = indexed(rows(COURSE / "datas" / f"{split}.jsonl"))
        require(questions.keys() == predictions.keys(), "missing or unknown IDs")
        if (run / "questions.jsonl").exists():
            require(indexed(rows(run / "questions.jsonl")) == questions, "unexpected inference input or labels")
    require({p.stem for p in (run / "traces").glob("*.jsonl")} == predictions.keys(), "trace coverage")
    repeats = {}
    for qid, row in predictions.items():
        try:
            repeats[qid] = check_row(run, row, info, docs)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"{run.name} query {qid}: {exc}") from exc
    result = {"split": split, "method": info["method"], "queries": count}
    if split in SCORED:
        result["statuses"] = dict(Counter(r["status"] for r in predictions.values()))
        result["usage"] = {k: distribution([r["usage"][k] for r in predictions.values()])
                           for k in ("model_input_tokens", "model_output_tokens", "elapsed_seconds", "tool_calls")}
        result["with_cleanup_grace"] = [k for k, r in predictions.items()
                                        if r["usage"]["elapsed_seconds"] > info["limits"]["max_seconds"]]
        result["repeated_model_calls"] = sum(repeats.values())
        result["queries_with_repeats"] = [k for k, v in repeats.items() if v]
    else:
        result["scope"] = "format_only"
    return predictions, result


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).strip('"“”')


def scores(predictions, labels):
    result = {}
    for qid, row in predictions.items():
        gold, docs = labels[qid], row["doc_ids"]
        answers, evidence = set(gold["gold_doc_ids"]), set(gold["evidence_doc_ids"])
        rank = next((i for i, d in enumerate(docs, 1) if d in answers), None)
        answer = row["answer"]
        values = {f"gold_hit_at_{k}": int(rank is not None and rank <= k) for k in (1, 5, 10)}
        values.update(evidence_recall_at_10=len(evidence.intersection(docs)) / len(evidence),
                      answer_em=int(bool(answer.strip()) and normalized(answer) == normalized(gold["answer"])))
        for key in ("tool_calls", "trace_events", "elapsed_seconds"):
            values[key] = row["usage"][key]
        result[qid] = {"rank": rank, "values": values}
    return result


def audit_scores(run, predictions, summary, labels):
    values = scores(predictions, labels)
    metrics = load(run / "metrics.json")
    require(metrics["evaluation_scope"] == "full_split", "partial evaluation")
    require(metrics["full_split_queries"] == len(predictions), "full split count")
    require(metrics["primary_metric"] == "gold_hit_at_10", "unexpected primary metric")
    for key in ("queries", "method", "split"):
        require(metrics[key] == summary[key], f"metrics mismatch: {key}")
    with (run / "per_query.csv").open(encoding="utf-8", newline="") as f:
        report = indexed(csv.DictReader(f))
    require(report.keys() == predictions.keys(), "per-query CSV coverage")
    totals = Counter()
    for qid, point in values.items():
        require(report[qid]["status"] == predictions[qid]["status"], f"{qid} status mismatch")
        for key, value in point["values"].items():
            require(math.isclose(float(report[qid][key]), value, abs_tol=1e-10), f"{qid} {key} mismatch")
            name = "mean_" + key if key in {"tool_calls", "trace_events", "elapsed_seconds"} else key
            totals[name] += value
    aggregate = {k: v / len(values) for k, v in totals.items()}
    aggregate["completion_rate"] = summary["statuses"].get("ok", 0) / len(values)
    aggregate["effect_points_out_of_6"] = round(aggregate["gold_hit_at_10"] * 6, 4)
    aggregate["incomplete_tool_usage_queries"] = sum(
        r["usage"].get("tool_calls_complete") is False for r in predictions.values())
    for key, value in aggregate.items():
        require(math.isclose(metrics[key], value, abs_tol=1e-10), f"{run.name} {key} mismatch")
    summary["metrics"] = aggregate
    return values


def compare(old, new, before, after):
    paired = {}
    for qid, point in new.items():
        a, b = old[qid]["rank"], point["rank"]
        change = ("gained" if a is None and b else "lost" if a and b is None else
                  "unchanged" if a == b else "improved" if b < a else "worsened")
        paired[qid] = {"before": a, "after": b, "change": change,
                       "ranking_changed": before[qid]["doc_ids"] != after[qid]["doc_ids"],
                       "evidence_delta": point["values"]["evidence_recall_at_10"]
                                         - old[qid]["values"]["evidence_recall_at_10"]}
    return {"gained": [q for q, r in paired.items() if r["change"] == "gained"],
            "lost": [q for q, r in paired.items() if r["change"] == "lost"],
            "first_gold_rank_changes": dict(Counter(p["change"] for p in paired.values())),
            "rankings_changed": sum(p["ranking_changed"] for p in paired.values())}, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--report", type=Path, help="new JSON file including paired ranks")
    args = parser.parse_args()
    docs = {d["doc_id"]: d for d in rows(COURSE / "corpus/documents.jsonl")}
    current, result = inspect(args.run, docs)
    split = result["split"]
    if args.baseline:
        require(split in SCORED, "test only supports format checks")
        previous, reference = inspect(args.baseline, docs)
        require(reference["split"] == split, "different splits")
    details = {}
    if split in SCORED:
        labels = indexed(rows(COURSE / "datas" / f"{split}_labels.jsonl"))
        require(labels.keys() == current.keys(), "label coverage")
        new = audit_scores(args.run, current, result, labels)
        if args.baseline:
            old = audit_scores(args.baseline, previous, reference, labels)
            result["baseline"] = reference
            result["comparison"], details = compare(old, new, previous, current)
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            json.dump({**result, "paired_ranks": details}, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as error:
        sys.exit(f"Verification failed: {error}")
