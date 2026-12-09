"""Fit the student to curated teacher actions, choose by held-out train loss."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx_lm import load
from mlx_lm.tuner.datasets import CacheDataset, ChatDataset
from mlx_lm.tuner.trainer import TrainingArgs, evaluate, train
from mlx_lm.tuner.utils import linear_to_lora_layers

from .smoke import MODEL, SEED, History, completion_loss
from .curate import COURSE, read_jsonl
from .model import REPO, REVISION


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n")


def prepare(data, split, tok, allowed):
    rows = read_jsonl(data/(split+".jsonl"))
    rows_out, counts, excluded = [], [], 0
    encoder = ChatDataset([], tok, mask_prompt=True)
    for row in rows:
        if row["split"] != split or row["id"] not in allowed:
            raise ValueError("Question outside permitted train subset")
        tokens, offset = encoder.process(row)
        if len(tokens) > 2048:
            excluded += 1
            continue
        if not 0 < offset < len(tokens) or row["messages"][-1]["role"]!="assistant":
            raise ValueError("Unusable supervision range")
        decoded = tok.decode(tokens[offset:], skip_special_tokens=True).strip()
        if decoded != row["messages"][-1]["content"].strip():
            raise ValueError("Loss mask includes non-target text")
        rows_out.append(row)
        counts.append({"id":row["id"],"turn":row["turn"],"masked":offset,"target":len(tokens)-offset})
    if not rows_out:
        raise ValueError("No usable targets")
    stats = dict(kept=len(rows_out), excluded_long=excluded, questions=len({r["id"] for r in rows_out}),
                 actions=Counter(r["action"] for r in rows_out), tiers=Counter(r["tier"] for r in rows_out),
                 tokens=sum(c["target"] for c in counts), masks=counts)
    return CacheDataset(ChatDataset(rows_out, tok, mask_prompt=True)),stats


def fit(data, output, epochs):
    import random
    output.mkdir(parents=True, exist_ok=False)
    np.random.seed(SEED)
    mx.random.seed(SEED)
    order = sorted(q["id"] for q in read_jsonl(COURSE/"datas/train.jsonl"))
    random.Random(SEED).shuffle(order)
    model, tok = load(str(MODEL))
    training, stats = prepare(data,"train",tok,set(order[:90]))
    valid, held = prepare(data,"valid",tok,set(order[90:]))
    write(output/"masks.json",{"train":stats,"valid":held})
    config = dict(model=REPO, revision=REVISION, seed=SEED, num_layers=8,
                  fine_tune_type="lora", lora_parameters=dict(rank=8,dropout=0.,scale=2.),
                  learning_rate=1e-5, batch_size=1, grad_accumulation_steps=1,
                  mask_prompt=True, max_seq_length=2048, epochs=epochs)
    model.freeze()
    linear_to_lora_layers(model, config["num_layers"], config["lora_parameters"])
    optimizer = optim.Adam(learning_rate=config["learning_rate"])
    started = time.monotonic()
    losses = []
    def validation():
        loss = evaluate(model,valid,1,-1,loss=completion_loss)
        if not math.isfinite(loss):
            raise ValueError("Non-finite validation loss")
        losses.append(loss)
        print("held out",len(losses)-1,loss,flush=True)
    validation()
    best = math.inf
    for epoch in range(1,epochs+1):
        folder = output/f"epoch_{epoch}"
        folder.mkdir()
        write(folder/"adapter_config.json",config)
        history = History()
        settings = TrainingArgs(batch_size=1,iters=len(training),steps_per_report=1,
            steps_per_save=len(training),adapter_file=folder/"adapters.safetensors",max_seq_length=2048)
        model.train()
        train(model,optimizer,training,args=settings,loss=completion_loss,training_callback=history)
        if len(history.steps)!=len(training) or history.steps[-1]["trained_tokens"]!=stats["tokens"]:
            raise ValueError("Training target count differs from the mask audit")
        write(folder/"steps.json",history.steps)
        validation()
        if losses[-1] < best:
            best, chosen = losses[-1], epoch
        else:
            break
    destination = output/"adapter"
    destination.mkdir()
    for f in ["adapter_config.json","adapters.safetensors"]:
        shutil.copy2(output/f"epoch_{chosen}"/f,destination/f)
    weights = mx.load(str(destination/"adapters.safetensors"))
    matrices = [w for k,w in weights.items() if k.endswith("lora_b")]
    if not matrices or not all(mx.all(mx.isfinite(w)).item() for w in weights.values()):
        raise ValueError("Missing or nonfinite weights")
    updated = sum(mx.any(w!=0).item() for w in matrices)
    if not updated:
        raise ValueError("Optimizer did not update LoRA")
    result = dict(validation_losses=losses, selected_epoch=chosen, epochs_run=len(losses)-1,
                  updates=(len(losses)-1)*len(training), seconds=time.monotonic()-started,
                  peak_mlx_bytes=mx.get_peak_memory(), b_matrices=len(matrices), updated=updated,
                  sha256=hashlib.sha256((destination/"adapters.safetensors").read_bytes()).hexdigest())
    write(output/"summary.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--epochs",type=int,default=2,choices=[1,2,3])
    args=parser.parse_args()
    fit(args.data,args.output,args.epochs)
