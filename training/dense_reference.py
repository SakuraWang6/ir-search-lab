"""Small CPU FP32 reference for checking the custom MLX inference code.

Uses separate Q, K, V projections, no padding, and a direct softmax to detect
fused projection, attention masking and classification head regressions.
"""
import json
import math

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from src.dense import Bert, PREFIX
from training.dense_models import BASE


def reference(model, inputs):
    folder = BASE / model
    config = json.loads((folder / "config.json").read_text())
    params = load_file(str(folder / "model.safetensors"))
    w = {k.removeprefix("bert."): v for k, v in params.items()}
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    seq = tokenizer.encode(*inputs)
    heads = config["num_attention_heads"]
    width = config["hidden_size"] // heads

    def linear(x, prefix):
        return x @ w[prefix + ".weight"].T + w[prefix + ".bias"]

    def norm(x, prefix):
        centered = x - x.mean(axis=-1, keepdims=True)
        var = (centered**2).mean(axis=-1, keepdims=True)
        return centered / np.sqrt(var + config["layer_norm_eps"]) * w[prefix + ".weight"] + w[prefix + ".bias"]

    x = norm(w["embeddings.word_embeddings.weight"][seq.ids]
             + w["embeddings.position_embeddings.weight"][:len(seq)]
             + w["embeddings.token_type_embeddings.weight"][seq.type_ids], "embeddings.LayerNorm")
    for n in range(config["num_hidden_layers"]):
        p = f"encoder.layer.{n}."
        q, k, v = [linear(x, p + "attention.self." + proj).reshape(-1, heads, width).transpose(1, 0, 2)
                   for proj in ("query", "key", "value")]
        logits = (q @ k.transpose(0, 2, 1)) / np.float32(math.sqrt(width))
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        context = ((weights / weights.sum(axis=-1, keepdims=True)) @ v).transpose(1, 0, 2)
        x = norm(x + linear(context.reshape(len(seq), -1), p + "attention.output.dense"),
                 p + "attention.output.LayerNorm")
        h = linear(x, p + "intermediate.dense")
        h = h * (1 + np.vectorize(math.erf, otypes=[np.float32])(h / np.float32(math.sqrt(2)))) / 2
        x = norm(x + linear(h, p + "output.dense"), p + "output.LayerNorm")
    if model == "minilm":
        return linear(np.tanh(linear(x[0], "pooler.dense")), "classifier")[0]
    return x[0] / np.linalg.norm(x[0])


if __name__ == "__main__":
    query = "Which city is the capital of France?"
    passage = "Paris is the capital of France."
    pair = (query, passage)
    # The longer unrelated input forces padding for the checked examples.
    vector = Bert("bge").encode([PREFIX + query, passage * 10])[0]
    cosine = vector @ reference("bge", [PREFIX + query])
    logit = Bert("minilm").encode([pair, (query, passage * 10)])[0]
    error = abs(logit - reference("minilm", pair))
    print(f"FP16 vs FP32: BGE cosine {cosine:.7f}, MiniLM logit absolute error {error:.5f}")
    assert cosine > 0.9999 and error < 0.1
