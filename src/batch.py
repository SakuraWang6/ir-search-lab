"""Persistent, offline worker with a per-question process watchdog and append-only traces."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback

from .index import ROOT, CORPUS
from .inference import Generator, compact, read_answer
from .ranking import Ranker

COURSE = ROOT / ".local/course"
sys.path.insert(0, str(COURSE))
from ir2026 import load_policy, load_questions, read_jsonl, write_jsonl

POLICY = load_policy(COURSE/"configs/default.json")
LIMITS = POLICY["limits"]
STUDENT = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
TEACHER = "mlx-community/Qwen2.5-7B-Instruct-4bit"
FIXED = ("p1","p2","p3","r0","q1","q2","q3","r1","r2","r3","r4")
AGENTS = ("teacher","a0","a1")


class Trace:
    def __init__(self, folder, qid):
        self.qid = qid
        self.path = folder / "traces" / (qid+".jsonl")
        self.path.write_text("")
        self.input_tokens = self.output_tokens = self.calls = self.count = 0
        self.cache = {}

    def text(self, doc):
        if doc not in self.cache:
            self.cache[doc] = (CORPUS / "docs" / (doc+".txt")).read_text(encoding="utf8")
        return self.cache[doc]

    def encoder(self, model):
        self.input_tokens += int(model.last_tokens)

    def stage(self, name, args, output, docs, start, kind="retrieval"):
        chars = len(compact(output))
        if kind == "model_tool":
            if chars > LIMITS["max_tool_output_chars"] or self.calls >= LIMITS["max_tool_calls"]:
                raise ValueError("Model tool budget exceeded")
            self.calls += 1
        event = dict(id=self.qid, seq=self.count+1, event_type=kind, tool=name, arguments=args,
                     output=output, doc_ids=docs, error=output.get("error") if isinstance(output,dict) else None, output_chars=chars,
                     elapsed_ms=round((time.monotonic()-start)*1000, 4))
        with self.path.open("a", encoding="utf8") as stream:
            stream.write(compact(event)+"\n")
        self.count += 1
        return output


def worker(conn, folder, variant, adapter):
    try:
        ranker = Ranker("q2" if variant in AGENTS else variant)
        model = Generator("teacher" if variant == "teacher" else "model", adapter)
        conn.send(("ready", None))
    except Exception:
        conn.send(("error", traceback.format_exc()))
        return
    while True:
        q = conn.recv()
        if q is None:
            return
        log = Trace(folder, q["id"])
        try:
            if variant in AGENTS:
                from .policy import rollout
                docs, quotes, answer = rollout(q["question"], ranker, model, log, folder)
            else:
                docs, spans, scores = ranker.rank(q["question"],log)
                quotes = ranker.evidence(docs, spans, scores, log)
                answer = read_answer(q["question"], quotes, model, log)
            if docs and not quotes:
                raise ValueError("No eligible evidence for final ranking")
            usage = dict(tool_calls=log.calls, trace_events=log.count, tool_calls_complete=True,
                         model_input_tokens=log.input_tokens, model_output_tokens=log.output_tokens,
                         token_notes="Online unpadded encoder and full prompt inputs. Generated MLX tokens only for outputs.")
            row = dict(id=q["id"], doc_ids=docs, evidence=quotes, answer=answer,
                       status="ok" if answer else "no_answer", usage=usage)
            conn.send(("result", row))
        except Exception:
            conn.send(("error", traceback.format_exc()))


def launch(folder, variant, adapter):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=worker, args=(child,folder,variant,adapter), daemon=True)
    proc.start()
    child.close()
    if not parent.poll(300):
        stop(proc, parent)
        raise RuntimeError("Model loading timed out")
    status, msg = parent.recv()
    if status != "ready":
        stop(proc, parent)
        raise RuntimeError(msg)
    return proc, parent


def stop(proc, conn):
    if proc.is_alive():
        try:
            conn.send(None)
        except (BrokenPipeError, OSError):
            pass
        proc.join(1)
    if proc.is_alive():
        proc.kill()
    proc.join()
    conn.close()


def metadata(split, variant, adapter):
    models = [TEACHER if variant == "teacher" else STUDENT]
    if variant in ("p3","q3","r2","r3","r4"):
        models.append("BAAI/bge-small-en-v1.5")
    if variant in ("r1","r2","r3"):
        models.append("cross-encoder/ms-marco-MiniLM-L6-v2")
    if adapter:
        import hashlib
        models.append("LoRA-"+hashlib.sha256((Path(adapter)/"adapters.safetensors").read_bytes()).hexdigest())
    return dict(POLICY, split=split, method=f"ir-lab-{variant}-v2", mode="coursework",
                method_type="agent" if variant in AGENTS else "retrieval", model=";".join(models))


def recover(trace):
    """Only an interrupted final write may be partial. Preserve earlier events."""
    raw = trace.read_bytes()
    if raw and not raw.endswith(b"\n"):
        trace.write_bytes(raw[:raw.rfind(b"\n")+1])
    return read_jsonl(trace)


def run(args):
    folder, variant, split = args.output, args.variant, args.split
    if variant == "teacher" and split != "train":
        raise ValueError("Teacher trajectories are train-only")
    if (variant == "a1") != bool(args.adapter):
        raise ValueError("Only A1 requires an adapter")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("A pilot needs a positive limit")
    if split == "test" and args.limit:
        raise ValueError("Test requires the full split")
    questions = load_questions(COURSE/"datas"/f"{split}.jsonl")
    if args.limit:
        questions = questions[:args.limit]
    info = metadata(split,variant,args.adapter)
    if args.limit:
        info["mode"] = "demo"
        info["limit"] = args.limit
    meta = folder / "run_info.json"
    results = folder / "results.jsonl"
    if args.resume:
        if json.loads(meta.read_text()) != info:
            raise ValueError("Cannot resume with different configuration")
        rows = read_jsonl(results) if results.exists() else []
        if [r["id"] for r in rows] != [q["id"] for q in questions[:len(rows)]]:
            raise ValueError("Unexpected checkpoint ordering")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        (folder/"traces").mkdir()
        (folder/"episodes").mkdir()
        meta.write_text(json.dumps(info, indent=2))
        rows = []
    proc = None
    start = time.monotonic()
    try:
        for q in questions[len(rows):]:
            if proc is None:
                proc, conn = launch(folder,variant,args.adapter)
            trace = folder/"traces"/(q["id"]+".jsonl")
            trace.write_text("")
            (folder/"episodes"/(q["id"]+".json")).unlink(missing_ok=True)
            t = time.monotonic()
            try:
                conn.send(q)
                if conn.poll(LIMITS["max_seconds"]-1):
                    kind, row = conn.recv()
                else:
                    kind, row = "timeout", "Worker reached wall-clock deadline"
            except (EOFError, OSError) as exc:
                kind, row = "error", str(exc)
            elapsed = time.monotonic()-t
            if kind != "result":
                stop(proc,conn)
                proc = None
                events = recover(trace)
                print(row, file=sys.stderr, flush=True)
                row = dict(id=q["id"], status=kind, answer="", doc_ids=[], evidence=[], error=row,
                           usage=dict(tool_calls=sum(e["event_type"]=="model_tool" for e in events),
                                      trace_events=len(events), tool_calls_complete=False,
                                      model_input_tokens=None, model_output_tokens=None,
                                      token_notes="Interrupted worker"))
            row["usage"]["elapsed_seconds"] = round(elapsed,5)
            rows.append(row)
            write_jsonl(results, rows)
            print(f'{len(rows)}/{len(questions)} {q["id"]} {row["status"]} {elapsed:.2f}s',flush=True)
            if len(rows)>=3 and all(r["status"]=="error" for r in rows[-3:]):
                raise RuntimeError("Three consecutive worker failures; inspect the run")
    finally:
        if proc is not None:
            stop(proc,conn)
    print("Invocation seconds", time.monotonic()-start, "peak child RSS", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    if not args.limit:
        cmd = ["--split", split, "--run-dir", str(folder)]
        subprocess.run([sys.executable, str(COURSE/"check_results.py"), *cmd, "--submission"], check=True)
        if split != "test":
            subprocess.run([sys.executable, str(COURSE/"evaluate.py"), *cmd], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["train","dev","test"])
    parser.add_argument("output", type=Path)
    parser.add_argument("variant", choices=FIXED+AGENTS)
    parser.add_argument("--adapter")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
