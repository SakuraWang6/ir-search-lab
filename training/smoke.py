"""QLoRA plumbing check only. Targets are heuristics, not teacher trajectories."""
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import mlx.core as mx
from mlx_lm import generate, load
import mlx.optimizers as optim
from mlx_lm.lora import CONFIG_DEFAULTS
from mlx_lm.tuner.trainer import TrainingArgs, train as fit, default_loss, evaluate
from mlx_lm.tuner.datasets import CacheDataset
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import ChatDataset
from src.index import ROOT, search

MODEL = ROOT / ".local/model"
OUT = ROOT / "output/qlora_smoke"
ADAPTER = OUT / "adapter"
SEED = 2026
SYSTEM = ('Choose the first document to read from the ranked candidates. '
          'Return exactly one JSON object: {"action":"read","doc_id":"<id>"}.')


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def samples():
    with (ROOT / ".local/course/datas/train.jsonl").open() as f:
        questions = sorted((json.loads(line) for line in f), key=lambda r: r["id"])
    random.Random(SEED).shuffle(questions)
    assert len(questions) == len({q["id"] for q in questions}) == 100
    for q in questions[:20] + questions[90:95]:
        hits, _ = search(q["question"], limit=3)
        ids = [h["doc_id"] for h in hits]
        yield {"id": q["id"], "ids": ids, "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": q["question"] + "\nRanked candidate IDs: " + ", ".join(ids)},
            {"role": "assistant", "content": json.dumps({"action": "read", "doc_id": ids[0]})},
        ]}


class History(TrainingCallback):
    def __init__(self):
        self.steps = []
        self.validation = []

    def on_train_loss_report(self, info):
        if not math.isfinite(info["train_loss"]):
            raise ValueError("Nonfinite training loss")
        self.steps.append(info)

    def on_val_loss_report(self, info):
        if not math.isfinite(info["val_loss"]):
            raise ValueError("Nonfinite validation loss")
        self.validation.append(info)


def completion_loss(model, batch, lengths):
    # mlx-lm 0.32.2 uses an inclusive upper bound; real positions end at length-1.
    return default_loss(model, batch, lengths - mx.array([0, 1]))


def train():
    import numpy as np
    OUT.mkdir(parents=True, exist_ok=False)
    mx.random.seed(SEED)
    np.random.seed(SEED)
    rows = list(samples())
    save("examples.json", rows)
    model, tok = load(str(MODEL))
    train_set = ChatDataset(rows[:20], tok, mask_prompt=True)
    valid_set = ChatDataset(rows[20:], tok, mask_prompt=True)
    checks = []
    for row in rows:
        tokens, offset = train_set.process(row)
        target = row["messages"][-1]["content"]
        decoded = tok.decode(tokens[offset:], skip_special_tokens=True).strip()
        if decoded != target or not 0 < offset < len(tokens) <= 2048:
            raise ValueError("Unexpected supervision span or truncation")
        checks.append({"id": row["id"], "masked": offset, "supervised": len(tokens)-offset})
    save("masks.json", checks)
    args = SimpleNamespace(**{**CONFIG_DEFAULTS, "model": str(MODEL), "seed": SEED,
        "train": True, "data": "train-only heuristic smoke fixture", "num_layers": 8,
        "batch_size": 1, "iters": 20, "val_batches": 5, "learning_rate": 1e-5,
        "steps_per_report": 1, "steps_per_eval": 20, "save_every": 20,
        "adapter_path": str(ADAPTER), "mask_prompt": True,
        "lora_parameters": {"rank": 8, "dropout": 0., "scale": 2.}})
    history = History()
    start = time.monotonic()
    model.freeze()
    linear_to_lora_layers(model, args.num_layers, args.lora_parameters)
    ADAPTER.mkdir()
    save("adapter/adapter_config.json", vars(args))
    settings = TrainingArgs(batch_size=1, iters=20, steps_per_report=1, steps_per_eval=20,
                            val_batches=5, steps_per_save=20, max_seq_length=2048,
                            adapter_file=ADAPTER / "adapters.safetensors")
    valid = CacheDataset(valid_set)
    fit(model, optim.Adam(learning_rate=args.learning_rate), CacheDataset(train_set),
        valid, args=settings, loss=completion_loss, training_callback=history)
    final_loss = evaluate(model, valid, 1, 5, loss=completion_loss)
    history.on_val_loss_report({"iteration": 20, "val_loss": final_loss})
    if history.steps[-1]["trained_tokens"] != sum(c["supervised"] for c in checks[:20]):
        raise ValueError("Supervision count differs from the unpadded targets")
    if len(history.steps) != 20 or not history.validation:
        raise ValueError("Incomplete training history")
    save("history.json", {"device": str(mx.default_device()), "seconds": time.monotonic()-start,
                           "peak_mlx_bytes": mx.get_peak_memory(), "updates": history.steps,
                           "validation": history.validation})


def reload_check():
    path = ADAPTER / "adapters.safetensors"
    weights = mx.load(str(path))
    b = [w for name, w in weights.items() if name.endswith("lora_b")]
    # MLX-LM initializes each B matrix to zero.
    if not b or not all(bool(mx.isfinite(w).all().item()) for w in weights.values()):
        raise ValueError("Missing or nonfinite adapter")
    changed = sum(bool(mx.any(w != 0).item()) for w in b)
    if not changed:
        raise ValueError("No LoRA B updates")
    model, tok = load(str(MODEL), adapter_path=str(ADAPTER))
    outputs = []
    for row in json.loads((OUT / "examples.json").read_text())[20:]:
        ids = tok.apply_chat_template(row["messages"][:-1], add_generation_prompt=True, return_dict=False)
        raw = generate(model, tok, prompt=ids, max_tokens=48, sampler=make_sampler(temp=0))
        try:
            obj = json.loads(raw)
            valid = isinstance(obj, dict) and obj.get("action") == "read" and obj.get("doc_id") in row["ids"]
        except ValueError:
            valid = False
        outputs.append({"id": row["id"], "raw": raw, "valid": valid})
    summary = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "bytes": path.stat().st_size, "b_matrices": len(b), "updated": changed,
               "valid_actions": sum(r["valid"] for r in outputs), "outputs": outputs}
    save("reload.json", summary)
    print(json.dumps(summary))
    if not summary["valid_actions"]:
        raise ValueError("No valid held-out read action")


if __name__ == "__main__":
    {"train": train, "reload": reload_check}[sys.argv[1]]()
