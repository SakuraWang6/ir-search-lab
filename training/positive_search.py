"""Ablate STOP supervision without changing prompts or the question-level split."""
from collections import Counter
import json

from .one_search import OUT, TARGET, read


def positive_data():
    output = OUT / "positive_search_data"
    output.mkdir(exist_ok=False)
    stats = {}
    for split in ("train", "valid"):
        rows = [r for r in read(TARGET / (split+".jsonl")) if r["action"] == "search"]
        if not rows or any(r["tier"] not in ("new_gold", "more_evidence") for r in rows):
            raise ValueError("Only measured positive rewrites are eligible")
        stats[split] = Counter(r["tier"] for r in rows)
        with (output / (split+".jsonl")).open("x") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False)+"\n")
    (output / "summary.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(stats)


if __name__ == "__main__":
    positive_data()
