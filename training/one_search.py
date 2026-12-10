"""Train-only one-shot rewrite supervision from measured retrieval gains.

Candidates are built before looking at the train labels, using only the question
and, when available, the teacher's first action. No answer or document text is
copied into the targets. STOP means none of the tried rewrites helped.
"""
from collections import Counter
import json
import random
import re

from src.index import ROOT, tokenize
from src.sparse import Sparse

OUT = ROOT / "output"
DATA = ROOT / ".local/course/datas"
TARGET = OUT / "one_search_data"
SYSTEM = ("Choose one short English keyword search for a complex question. Focus on the clue "
          "most likely to occur in the requested source. Keep names, dates and specific words. "
          "Output only the query, without explanations or quotation marks. If no useful rewrite "
          "is apparent, output STOP.")
FILLER = set("""this that then there their they with what were when which whom whose these those
have from some between name also into would about looking following first last given after before
same where known other during please could question answer particular person individual year years
time according such following being mentioned details based around only more than does full""".split())


def prompt(query):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": query}]


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def proposals(question, teacher):
    if teacher.get("action") == "search":
        yield "teacher", teacher["value"]
    parts = re.split(r"(?<=[.?!;])\s+|\n+", question)
    terms = []
    for part in parts:
        content = [w for w in tokenize(part) if (len(w) > 3 or w.isdigit()) and w not in FILLER]
        if len(content) >= 2:
            yield "clause", " ".join(content[:16])
        terms.extend(content)
    for i in range(0, len(terms)-1, 3):
        yield "window", " ".join(terms[i:i+6])


def choose(candidates, anchor, label):
    gold = set(label["gold_doc_ids"])
    evidence = set(label["evidence_doc_ids"])
    # Preserve the top six; use the same quota of four as the guarded replay.
    old = set(anchor)
    best = (0, 0, 0, 0)
    result = dict(tier="stop", source="none", target="STOP")
    for source, query, hits in candidates:
        combined = list(dict.fromkeys(anchor[:6] + hits[:4] + anchor))[:10]
        new = set(combined)
        gain = int(bool(gold & new)) - int(bool(gold & old))
        evidence_gain = len(new & evidence) - len(old & evidence)
        if gain < 0 or (gain == 0 and evidence_gain <= 0):
            continue
        rank = next((i for i, d in enumerate(hits, 1) if d in (gold | evidence) - old), 99)
        key = (gain, evidence_gain, -rank, -len(query))
        if key > best:
            best = key
            result = dict(tier="new_gold" if gain else "more_evidence", source=source, target=query)
    return result


def main():
    questions = {r["id"]: r["question"] for r in read(DATA / "train.jsonl")}
    if len(questions) != 100:
        raise ValueError("Expected 100 train questions")
    order = sorted(questions)
    random.Random(2026).shuffle(order)
    engine = Sparse()
    records = {}
    for i, q in enumerate(order):
        episode = json.loads((OUT / "train_teacher/episodes" / (q+".json")).read_text())
        if episode["id"] != q:
            raise ValueError("Incorrect training episode")
        seen = set()
        candidates = []
        for source, query in proposals(questions[q], episode["steps"][0]):
            if query in seen or len(query) > 180:
                continue
            seen.add(query)
            hits = engine.best(engine.scores(query), 4)
            candidates.append((source, query, [h["doc_id"] for h in hits]))
        records[q] = (candidates, episode["initial"])
        if i % 10 == 9:
            print("train search", i+1, flush=True)
    labels = {r["id"]: r for r in read(DATA / "train_labels.jsonl")}
    if set(labels) != set(order):
        raise ValueError("Incomplete train labels")
    TARGET.mkdir(exist_ok=False)
    stats = {}
    for split, subset in (("train", order[:90]), ("valid", order[90:])):
        counts = Counter()
        with (TARGET / (split+".jsonl")).open("w") as f:
            for q in subset:
                choice = choose(*records[q], labels[q])
                counts[choice["tier"]] += 1
                counts["source_" + choice["source"]] += 1
                messages = prompt(questions[q]) + [{"role": "assistant", "content": choice["target"]}]
                row = dict(id=q, split=split, action="stop" if choice["tier"]=="stop" else "search",
                           turn=0, tier=choice["tier"], source=choice["source"], messages=messages)
                f.write(json.dumps(row, ensure_ascii=False)+"\n")
        stats[split] = counts
    (TARGET / "summary.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(stats)


if __name__ == "__main__":
    main()
