"""CPU-only audit of teacher trajectories, policy targets, QLoRA masks and weights.

.venv/bin/python tests/verify_training.py [--a1 output/dev_a1]
No MLX imports, downloads, generation or test split access. An optional A1 dev
run links the chosen adapter's digest to its independently checked outputs.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import struct
import sys

from tokenizers import Tokenizer
from verify_experiments import (COURSE, audit_scores, check_fields, indexed, inspect,
                                load, normalized, number, require, rows, source)

ROOT = COURSE.parents[1]
TEACHER = ROOT / "output/train_teacher"
DATA = ROOT / "output/policy_data"
FIT = ROOT / "output/policy_fit"
FINAL = '\nNo more tools. Return {"finish":"exact answer"} or {"finish":"UNKNOWN"}.'
STUDENT = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


def constant(path, name):
    # Read a literal from the published configuration without executing model code.
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    return next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", None) == name)


def verify_episode(question, result, episode, events, docs, instructions):
    qid = result["id"]
    require(episode["id"] == qid and episode["answer"] == result["answer"]
            and episode["final"] == result["doc_ids"], f"{qid}: episode/result mismatch")
    stages = {e["tool"]: e for e in events}
    require(episode["initial"] == stages["final_ranking"]["doc_ids"], f"{qid}: initial ranking")
    require(episode["final"] == stages["agent_fusion"]["doc_ids"], f"{qid}: final ranking")
    steps = episode["steps"]
    tools = [e for e in events if e["event_type"] == "model_tool"]
    replies = [e["output"] for e in events if e["tool"] == "generate"]
    require(1 <= len(steps) == len(replies) == 1 + len(tools) <= 3, f"{qid}: turns")
    for side in ("input_tokens", "output_tokens"):
        require(sum(out[side] for out in replies) == result["usage"]["model_" + side], f"{qid}: {side}")
    first = steps[0]["messages"][1]["content"]
    prefix = "Question: " + question + "\nInitial candidates: "
    require(first.startswith(prefix), f"{qid}: question contamination")
    initial = json.loads(first[len(prefix):])
    require([c["id"] for c in initial] == episode["initial"][:4], f"{qid}: initial visibility")
    history = [{"role": "system", "content": instructions}, {"role": "user", "content": first}]
    seen = set()
    shown = []
    requests = set()

    def observe(entries, field, limit):
        for item in entries:
            require(set(item) == {"id", field}, f"{qid}: extra observation fields")
            doc, snippet = item["id"], item[field]
            require(0 < len(snippet) <= limit and snippet in source(docs, doc), f"{qid}: altered observation")
            seen.add(doc)
            shown.append((doc, snippet))

    observe(initial, "snippet", 150)
    for turn, step in enumerate(steps):
        if turn == 2:
            history[-1]["content"] += FINAL
        require(step["messages"] == history and step["raw"] == replies[turn]["raw"], f"{qid}: turn {turn}")
        if turn == len(tools):
            if step["valid"]:
                require(step["action"] == "finish", f"{qid}: missing tool event")
            break
        event = tools[turn]
        name, value, observation = event["tool"], step["value"], event["output"]
        require(step["valid"] and name in ("search", "read") and step["action"] == name
                and event["arguments"] == {name: value}, f"{qid}: invalid tool action")
        require(step["returned"] == event["doc_ids"] and step["observation"] == observation, f"{qid}: trace drift")
        key = (name, value.casefold())
        require(step["duplicate"] == (key in requests), f"{qid}: duplicate flag")
        requests.add(key)
        if step["duplicate"]:
            require(not event["doc_ids"] and observation.get("error"), f"{qid}: duplicate executed")
        elif name == "search":
            hits = observation["hits"]
            require(len(hits) <= 5 and [h["id"] for h in hits] == event["doc_ids"], f"{qid}: hits")
            observe(hits, "snippet", 250)
        else:
            require(value in seen and value == observation["id"] and event["doc_ids"] == [value],
                    f"{qid}: unseen read")
            observe([observation], "text", 900)
        serialized = json.dumps(observation, ensure_ascii=False, separators=(",", ":"))
        history.extend([{"role": "assistant", "content": step["raw"]},
                        {"role": "user", "content": "Tool observation: " + serialized}])
    if result["answer"]:
        require(any(result["answer"] in text and d == quote["doc_id"] and text in quote["text"]
                    for d, text in shown for quote in result["evidence"]), f"{qid}: unobserved answer")


def teacher_targets(episode, label):
    """Reconstruct the eligible targets from annotated IDs and actual tool returns."""
    visible = set(episode["initial"][:4])
    gold = set(label["gold_doc_ids"])
    relevant = gold | set(label["evidence_doc_ids"])
    eligible = {}
    for turn, step in enumerate(episode["steps"]):
        if not step["valid"] or step.get("duplicate"):
            continue
        name, value = step["action"], step["value"]
        raw = json.loads(step["raw"])
        require(list(raw) == [name] and str(raw[name]).strip() == value, "parsed action differs from teacher")
        new = set(step.get("returned", [])) - visible
        visible.update(new)
        if name == "finish":
            if not (episode["answer"] == value and normalized(value) == normalized(label["answer"])
                    and gold.intersection(episode["final"])):
                continue
            tier = "correct_finish"
        elif name == "read":
            if value not in relevant or not step["observation"]["text"]:
                continue
            tier = "read_labeled"
        elif new & gold:
            tier = "new_gold"
        elif new & relevant:
            tier = "new_evidence"
        elif turn == 0 and len(new) >= 3 and 2 <= len(re.findall("[a-z0-9]+", value.lower())) <= 16:
            tier = "exploration_only"
        else:
            continue
        eligible[turn] = tier
    if len(eligible) > 1 and eligible.get(0) == "exploration_only":
        del eligible[0]
    return eligible


def verify_teacher(docs):
    metadata = load(TEACHER / "run_info.json")
    require(metadata["split"] == "train" and metadata["method"] == "ir-lab-teacher-v2"
            and metadata["method_type"] == "agent", "not the train teacher")
    predictions, summary = inspect(TEACHER, docs)
    questions = indexed(rows(COURSE / "datas/train.jsonl"))
    instructions = constant("src/policy.py", "INSTRUCTIONS")
    episodes = {}
    for qid, result in predictions.items():
        if result["status"] not in {"ok", "no_answer"}:
            continue
        episode = load(TEACHER / f"episodes/{qid}.json")
        check_fields(episode)
        events = rows(TEACHER / f"traces/{qid}.jsonl")
        verify_episode(questions[qid]["question"], result, episode, events, docs, instructions)
        episodes[qid] = episode
    labels = indexed(rows(COURSE / "datas/train_labels.jsonl"))
    audit_scores(TEACHER, predictions, summary, labels)
    order = sorted(questions)
    random.Random(2026).shuffle(order)
    data = load(DATA / "summary.json")
    require(data["raw_episodes"] == len(order) == 100 and data["missing_episodes"] == 100 - len(episodes)
            and data["actions"] == sum(len(ep["steps"]) for ep in episodes.values()), "teacher coverage")
    groups = {}
    for split, allowed in (("train", order[:90]), ("valid", order[90:])):
        group = rows(DATA / (split + ".jsonl"))
        require(group, f"empty {split} targets")
        check_fields(group)
        expected = {(qid, turn): tier for qid in allowed if qid in episodes
                    for turn, tier in teacher_targets(episodes[qid], labels[qid]).items()}
        require(len(group) == len(expected) and {(r["id"], r["turn"]): r["tier"] for r in group} == expected,
                f"{split}: missing, duplicate or unverified target")
        for row in group:
            step = episodes[row["id"]]["steps"][row["turn"]]
            require(row["split"] == split and row["action"] == step["action"]
                    and row["messages"] == step["messages"] + [{"role": "assistant", "content": step["raw"]}],
                    f"{split}: unexpected target or context")
        stats = data["groups"][split]
        require(stats["targets"] == len(group) and stats["questions"] == len(allowed)
                and stats["retained_questions"] == len({r["id"] for r in group})
                and stats["tiers"] == Counter(r["tier"] for r in group)
                and stats["actions"] == Counter(r["action"] for r in group), f"{split}: counts")
        groups[split] = group
    return groups


def token_range(tok, messages):
    """Qwen2.5 chat template for plain system/user/assistant messages, with no tools."""
    prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages[:-1])
    prompt += "<|im_start|>assistant\n"
    target = messages[-1]["content"]
    ids = tok.encode(prompt + target + "<|im_end|>\n", add_special_tokens=False).ids
    prefix = tok.encode(prompt, add_special_tokens=False).ids
    require(ids[:len(prefix)] == prefix and tok.decode(ids[len(prefix):]).strip() == target.strip(),
            "assistant target crosses mask boundary")
    return len(prefix), len(ids) - len(prefix)


def verify_masks(groups):
    masks = load(FIT / "masks.json")
    path = ROOT / ".local/model/tokenizer.json"
    expected_hash = load(ROOT / "training/model_hashes.json")["tokenizer.json"]
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash, "tokenizer mismatch")
    tok = Tokenizer.from_file(str(path))
    for split, group in groups.items():
        checked, kept = [], []
        for row in group:
            offset, target = token_range(tok, row["messages"])
            if offset + target <= 2048:
                checked.append(dict(id=row["id"], turn=row["turn"], masked=offset, target=target))
                kept.append(row)
        stats = masks[split]
        require(checked and stats["masks"] == checked and stats["tokens"] == sum(r["target"] for r in checked),
                f"{split}: token masks")
        require(stats["kept"] == len(checked) and stats["excluded_long"] == len(group) - len(checked)
                and stats["questions"] == len({r["id"] for r in kept})
                and stats["actions"] == Counter(r["action"] for r in kept)
                and stats["tiers"] == Counter(r["tier"] for r in kept), f"{split}: retained targets")
    return masks


def verify_fit(masks):
    result = load(FIT / "summary.json")
    config = load(FIT / "adapter/adapter_config.json")
    require(config["model"] == STUDENT and config["revision"] == constant("training/model.py", "REVISION")
            and config["mask_prompt"] is True and config["max_seq_length"] == 2048
            and config["batch_size"] == config["grad_accumulation_steps"] == 1
            and config["fine_tune_type"] == "lora" and config["seed"] == 2026, "training configuration")
    losses = result["validation_losses"]
    epochs = result["epochs_run"]
    require(1 <= epochs <= config["epochs"] and len(losses) == epochs + 1 and all(map(number, losses)),
            "validation history")
    chosen = min(range(1, len(losses)), key=losses.__getitem__)
    require(result["selected_epoch"] == chosen, "selected adapter is not the best trained checkpoint")
    targets = [r["target"] for r in masks["train"]["masks"]]
    require(result["updates"] == epochs * len(targets) and result["seconds"] > 0
            and result["peak_mlx_bytes"] > 0, "optimizer accounting")
    for epoch in range(1, epochs + 1):
        folder = FIT / f"epoch_{epoch}"
        require(load(folder / "adapter_config.json") == config, "inconsistent epoch config")
        steps = load(folder / "steps.json")
        require([r["iteration"] for r in steps] == list(range(1, len(targets) + 1))
                and all(number(r["train_loss"]) for r in steps), f"epoch {epoch}: incomplete updates")
        counts = [0] + [r["trained_tokens"] for r in steps]
        require(sorted(b - a for a, b in zip(counts, counts[1:])) == sorted(targets),
                f"epoch {epoch}: unmasked prompt or padding")
    data = (FIT / "adapter/adapters.safetensors").read_bytes()
    require(data == (FIT / f"epoch_{chosen}/adapters.safetensors").read_bytes()
            and hashlib.sha256(data).hexdigest() == result["sha256"], "adapter selection or digest")
    start = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:start])
    updated = total = 0
    for key, tensor in header.items():
        if key == "__metadata__":
            continue
        lo, hi = tensor["data_offsets"]
        require(tensor["dtype"] == "F32" and 0 <= lo < hi <= len(data) - start
                and hi - lo == math.prod(tensor["shape"]) * 4, "invalid adapter tensor")
        values = memoryview(data)[start + lo:start + hi]
        require(all(math.isfinite(v) for v, in struct.iter_unpack("<f", values)), "non-finite adapter")
        if key.endswith("lora_b"):
            total += 1
            updated += any(v != 0 for v, in struct.iter_unpack("<f", values))
    require(0 < updated == result["updated"] and total == result["b_matrices"], "LoRA B matrix counts")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a1", type=Path, help="optional full dev run using the selected adapter")
    args = parser.parse_args()
    docs = {d["doc_id"]: d for d in rows(COURSE / "corpus/documents.jsonl")}
    groups = verify_teacher(docs)
    masks = verify_masks(groups)
    fit = verify_fit(masks)
    if args.a1:
        info = load(args.a1 / "run_info.json")
        require(info["split"] == "dev" and info["method"] == "ir-lab-a1-v2"
                and info["model"] == STUDENT + ";LoRA-" + fit["sha256"], "A1 adapter or split mismatch")
        results, summary = inspect(args.a1, docs)
        audit_scores(args.a1, results, summary, indexed(rows(COURSE / "datas/dev_labels.jsonl")))
    print(json.dumps({"targets": {k: v["kept"] for k, v in masks.items()},
                      "a1_dev_verified": bool(args.a1), **fit}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        sys.exit(f"Training verification failed: {error}")
