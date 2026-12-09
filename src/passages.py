"""Overlapping, sentence-aware windows in original Python character offsets."""
import json
import os
import time
from .index import CORPUS, ROOT, fingerprint

PATH = ROOT / ".local/passages.jsonl"


def windows(text, width=1000, overlap=160):
    if not 0 <= overlap < width // 2:
        raise ValueError("Window overlap must be smaller than half the width")
    start = 0
    while start < len(text):
        end = min(len(text), start + width)
        if end < len(text):
            low = start + width * 3 // 4
            cut = max(text.rfind(mark, low, end) for mark in ("\n", ". ", "? ", "! "))
            if cut < low:
                cut = text.rfind(" ", low, end)
            if cut >= low:
                end = cut + 1
        yield start, end
        if end == len(text):
            return
        start = end - overlap


def build():
    start = time.monotonic()
    count = 0
    tmp = PATH.with_suffix(".tmp")
    with tmp.open("w") as out, (CORPUS / "documents.jsonl").open() as f:
        for line in f:
            doc = json.loads(line)
            text = (CORPUS / doc["path"]).read_text(encoding="utf8")
            for a, b in windows(text):
                out.write(json.dumps([doc["doc_id"], a, b]) + "\n")
                count += 1
    os.replace(tmp, PATH)
    meta = {"passages": count, "manifest": fingerprint(), "seconds": time.monotonic()-start}
    PATH.with_suffix(".meta.json").write_text(json.dumps(meta))
    print(meta)


if __name__ == "__main__":
    build()
