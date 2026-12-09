"""One isolated full-context optimizer update. This is a capacity test only."""
import json
import math
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx.utils import tree_flatten

from .smoke import MODEL, OUT, SEED, completion_loss, save
from src.index import CORPUS


def main():
    mx.random.seed(SEED)
    row = json.loads((OUT / "examples.json").read_text())[0]
    model, tok = load(str(MODEL))
    model.freeze()
    linear_to_lora_layers(model, 8, {"rank": 8, "scale": 2., "dropout": 0.})
    model.train()
    # Fill the context with actual retrieved text. Only the final read action is supervised.
    passages = []
    for doc in row["ids"]:
        passages.append((CORPUS / "docs" / f"{doc}.txt").read_text(encoding="utf8")[:20000])
    context = tok.encode("\n".join(passages), add_special_tokens=False)
    prompt = tok.apply_chat_template(row["messages"][:-1], return_dict=False, add_generation_prompt=True)
    full = tok.apply_chat_template(row["messages"], return_dict=False)
    assert full[:len(prompt)] == prompt
    tokens = context[:2048-len(full)] + full
    assert len(tokens) == 2048
    offset = len(tokens) - len(full) + len(prompt)
    start = time.monotonic()
    optimizer = optim.Adam(learning_rate=1e-5)
    (loss, count), grads = nn.value_and_grad(model, completion_loss)(
        model, mx.array([tokens]), mx.array([[offset, len(tokens)]]))
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state, loss, count)
    updated = sum(bool(mx.any(w != 0).item()) for name, w in tree_flatten(model.trainable_parameters())
                  if name.endswith("lora_b"))
    if count.item() != len(full)-len(prompt) or not math.isfinite(loss.item()) or not updated:
        raise ValueError("Invalid full-context update")
    stats = dict(length=len(tokens), supervised=count.item(), loss=loss.item(),
                 updated=updated, peak_mlx_bytes=mx.get_peak_memory(), seconds=time.monotonic()-start)
    save("long_context.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
