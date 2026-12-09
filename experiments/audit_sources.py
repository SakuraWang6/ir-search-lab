"""Counterfactual on saved dev predictions only. Never rewrites official outputs."""
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT / ".local/course"
RUN = ROOT / "output/dev_reader"
sys.path.insert(0, str(COURSE))
from ir2026 import normalize_answer, read_jsonl


def locate(raw, evidence):
    """Reassign only when a complete literal answer has one unambiguous source."""
    try:
        response = json.loads(raw)
        answer = response["answer"].strip()
        source = response["source"]
    except (ValueError, KeyError, AttributeError, TypeError):
        return None
    if not (type(source) is int and 1 <= source <= len(evidence) and 0 < len(answer) <= 140):
        return None
    exact = re.compile(r"(?<!\w)(?<!\d[.,])" + re.escape(answer) + r"(?!\w)(?![.,]\d)")
    matches = [i for i, e in enumerate(evidence, 1) if exact.search(e["text"])]
    if len(matches) == 1 and matches[0] != source:
        return answer, matches[0]
    return None


def main():
    predictions = {}
    for row in read_jsonl(RUN / "results.jsonl"):
        if row["status"] != "no_answer":
            continue
        trace = read_jsonl(RUN / "traces" / (row["id"] + ".jsonl"))
        aligned = locate(trace[-1]["output"]["raw"], row["evidence"])
        if aligned:
            predictions[row["id"]] = aligned
    # No label access before all source decisions are frozen.
    labels = read_jsonl(COURSE / "datas/dev_labels.jsonl")
    assert len(labels) == 50
    correct = [r["id"] for r in labels if r["id"] in predictions and
               normalize_answer(predictions[r["id"]][0]) == normalize_answer(r["answer"])]
    print(json.dumps({"newly_accepted": len(predictions), "additional_exact": len(correct),
                      "additional_non_matches": len(predictions)-len(correct),
                      "matched_question_ids": correct}, indent=2))


if __name__ == "__main__":
    main()
