"""Offline BERT inference for the project's two pinned checkpoints on Apple Silicon."""
import hashlib
import json
from functools import lru_cache
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

from src.index import CORPUS, ROOT, fingerprint
from training.dense_models import BASE, MODELS, verify

PASSAGES = ROOT / ".local/passages.jsonl"
PREFIX = "Represent this sentence for searching relevant passages: "
INDEX = ROOT / ".local/dense"
SHARD = 2048
BATCH = 32


class Bert:
    """The two BERTs share an encoder but have different pooling and output heads."""

    def __init__(self, name):
        verify(name)
        folder = BASE / name
        config = json.loads((folder / "config.json").read_text())
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.classifier = name == "minilm"
        self.layers = config["num_hidden_layers"]
        self.heads = config["num_attention_heads"]
        self.eps = config["layer_norm_eps"]
        weights = mx.load(str(folder / "model.safetensors"))
        self.w = w = {k.removeprefix("bert."): v.astype(mx.float16)
                      for k, v in weights.items() if not k.endswith("position_ids")}
        # Fuse the three attention projections into one matrix multiply.
        for i in range(self.layers):
            prefix = f"encoder.layer.{i}.attention.self."
            for suffix in (".weight", ".bias"):
                w[prefix + "qkv" + suffix] = mx.concatenate([
                    w.pop(prefix + key + suffix) for key in ("query", "key", "value")])
        mx.eval(w)

    def forward(self, ids, types, mask):
        w = self.w

        def linear(x, name):
            return mx.addmm(w[name + ".bias"], x, w[name + ".weight"].T)

        def norm(x, name):
            return mx.fast.layer_norm(x, w[name + ".weight"], w[name + ".bias"], self.eps)

        n, length = ids.shape
        x = norm(w["embeddings.word_embeddings.weight"][ids]
                 + w["embeddings.position_embeddings.weight"][:length]
                 + w["embeddings.token_type_embeddings.weight"][types],
                 "embeddings.LayerNorm")
        width = x.shape[-1] // self.heads
        bias = mx.where(mask[:, None, None, :], 0., -1e4).astype(x.dtype)
        for i in range(self.layers):
            p = f"encoder.layer.{i}."
            qkv = linear(x, p + "attention.self.qkv")
            q, k, v = qkv.reshape(n, length, 3, self.heads, width).transpose(2, 0, 3, 1, 4)
            h = mx.fast.scaled_dot_product_attention(q, k, v, scale=width**-0.5, mask=bias)
            h = h.transpose(0, 2, 1, 3).reshape(n, length, -1)
            x = norm(x + linear(h, p + "attention.output.dense"), p + "attention.output.LayerNorm")
            h = nn.gelu(linear(x, p + "intermediate.dense"))
            x = norm(x + linear(h, p + "output.dense"), p + "output.LayerNorm")
        cls = x[:, 0]
        if self.classifier:
            return linear(mx.tanh(linear(cls, "pooler.dense")), "classifier")[:, 0]
        cls = cls.astype(mx.float32)
        return cls / mx.linalg.norm(cls, axis=1, keepdims=True)

    def encode(self, texts):
        encodings = self.tokenizer.encode_batch(texts)
        self.last_tokens = sum(len(e) for e in encodings)
        order = sorted(range(len(texts)), key=lambda i: len(encodings[i]))
        outputs = []
        for start in range(0, len(order), BATCH):
            subset = [encodings[i] for i in order[start:start+BATCH]]
            length = ((len(subset[-1]) + 15) // 16) * 16
            for e in subset:
                e.pad(length)
            ids = mx.array([e.ids for e in subset])
            types = mx.array([e.type_ids for e in subset])
            mask = mx.array([e.attention_mask for e in subset], dtype=mx.bool_)
            out = self.forward(ids, types, mask)
            mx.async_eval(out)
            outputs.append(out)
        result = np.asarray(mx.concatenate(outputs), dtype=np.float32)[np.argsort(order)]
        if not np.isfinite(result).all():
            raise ValueError("Non-finite encoder output")
        return result


def passages():
    meta = json.loads(PASSAGES.with_suffix(".meta.json").read_text())
    with PASSAGES.open() as f:
        rows = [json.loads(line) for line in f]
    if not rows or meta["manifest"] != fingerprint() or meta["passages"] != len(rows):
        raise ValueError("Rebuild passage inventory before encoding")
    return rows


@lru_cache(maxsize=8)
def document(doc_id):
    return (CORPUS / "docs" / f"{doc_id}.txt").read_text(encoding="utf8")


def index_dir():
    key = hashlib.sha256(PASSAGES.read_bytes())
    key.update((fingerprint() + MODELS["bge"][1] + "fp16-cls-v1").encode())
    return INDEX / key.hexdigest()


def read_vectors(path, expected):
    vectors = np.load(path, mmap_mode="r", allow_pickle=False)
    if vectors.shape != (expected, 384) or vectors.dtype != np.float16:
        raise ValueError(f"Invalid shape or dtype in {path}")
    return vectors


def build(max_shards=None):
    rows = passages()
    folder = index_dir()
    folder.mkdir(parents=True, exist_ok=True)
    model = Bert("bge")
    started = time.monotonic()
    processed = 0
    for start in range(0, len(rows), SHARD):
        if max_shards is not None and start >= max_shards * SHARD:
            return
        target = folder / f"{start}.npy"
        if target.exists():
            read_vectors(target, min(SHARD, len(rows)-start))
            continue
        texts = [document(doc_id)[a:b] for doc_id, a, b in rows[start:start+SHARD]]
        vectors = model.encode(texts)
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=0.001):
            raise ValueError("BGE output norm invalid")
        tmp = target.with_suffix(".building")
        with tmp.open("wb") as f:
            np.save(f, vectors.astype(np.float16))
        tmp.replace(target)
        processed += len(texts)
        elapsed = time.monotonic() - started
        print(json.dumps(dict(completed=start+len(texts), total=len(rows), seconds=round(elapsed, 2),
                              rate=round(processed/elapsed, 2), peak_bytes=mx.get_peak_memory(),
                              tokens=model.last_tokens)), flush=True)


class Reranker:
    """MS MARCO cross-encoder logits, in the order of the original passage list."""

    def __init__(self):
        self.encoder = Bert("minilm")
        self.query_tokenizer = Tokenizer.from_file(str(BASE / "minilm/tokenizer.json"))
        self.encoder.tokenizer.enable_truncation(max_length=512, strategy="only_second")
        self.last_tokens = 0

    def score(self, query, passages):
        self.last_tokens = 0
        if not passages:
            return []
        # Leave room for evidence even for a pathological query. Preserve the
        # exact input characters of ordinary questions and truncate only the passage.
        tokens = self.query_tokenizer.encode(query, add_special_tokens=False)
        if len(tokens) > 384:
            query = query[:tokens.offsets[383][1]]
        values = self.encoder.encode([(query, text) for text in passages])
        self.last_tokens = self.encoder.last_tokens
        return values.tolist()


class Dense:
    """Exact cosine search, reducing all passages to each document's best window."""

    def __init__(self):
        self.rows = passages()
        folder = index_dir()
        vectors = np.empty((len(self.rows), 384), dtype=np.float16)
        for start in range(0, len(self.rows), SHARD):
            path = folder / f"{start}.npy"
            if not path.exists():
                raise FileNotFoundError(f"Incomplete index; run python -m src.dense. Missing {path}")
            dest = vectors[start:start+SHARD]
            dest[:] = read_vectors(path, len(dest))
        if not np.isfinite(vectors).all():
            raise ValueError("Non-finite values in dense index")
        self.vectors = mx.array(vectors)
        self.encoder = Bert("bge")
        self.last_tokens = 0

    def search(self, query, limit=100):
        self.last_tokens = 0
        if limit <= 0 or not query.strip():
            return []
        vector = self.encoder.encode([PREFIX + query])[0]
        self.last_tokens = self.encoder.last_tokens
        scores = np.asarray(self.vectors @ mx.array(vector))
        hits = []
        seen = set()
        for i in np.argsort(-scores, kind="stable"):
            doc_id, start, end = self.rows[i]
            if doc_id in seen:
                continue
            seen.add(doc_id)
            hits.append(dict(doc_id=doc_id, score=float(scores[i]), start=start, end=end))
            if len(hits) == limit:
                break
        return hits


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-shards", type=int)
    build(parser.parse_args().max_shards)
