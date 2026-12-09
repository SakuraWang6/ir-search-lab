"""Official solve adapter. Retrieve first, then choose verbatim evidence."""
import time
from .index import search, tokenize


def best_span(text, weights, width=720, stride=360):
    best = None
    for start in range(0, len(text), stride):
        excerpt = text[start:start+width]
        if len(excerpt) < 20:
            break
        score = sum(weights.get(t, 0.0) for t in sorted(set(tokenize(excerpt))))
        if best is None or score > best[0]:
            best = score, start, excerpt
        if start + width >= len(text):
            break
    return best


def solve(question, tools, config):
    query = question["question"]
    start = time.monotonic()
    hits, weights = search(query)
    tools.record_retrieval("bm25", {"query": query, "k": 100, "k1": 1.2, "b": .75},
                           {"hits": hits}, [h["doc_id"] for h in hits],
                           (time.monotonic()-start)*1000)
    start = time.monotonic()
    docs = [h["doc_id"] for h in hits[:config["limits"]["max_doc_ids"]]]
    spans = []
    for doc in docs:
        span = best_span(tools.corpus.text(doc), weights)
        if span:
            score, offset, excerpt = span
            spans.append({"doc_id": doc, "start": offset, "text": excerpt, "score": score})
    spans.sort(key=lambda x: -x["score"])
    selected = spans[:config["limits"]["max_evidence_quotes"]]
    tools.record_retrieval("select_windows", {"width": 720, "stride": 360},
                           {"selected": selected}, docs, (time.monotonic()-start)*1000)
    evidence = [{"doc_id": s["doc_id"], "text": s["text"]} for s in selected]
    result = {"doc_ids": docs if evidence else [], "evidence": evidence,
              "status": "no_answer", "answer": "", "usage": {}}
    if config["model"] and evidence:
        from .reader import answer
        answer(query, evidence, result, tools)
    return result
