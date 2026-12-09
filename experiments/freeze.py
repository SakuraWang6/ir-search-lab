"""Freeze the dev-only choice before any test inference."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
VARIANTS = "r0 q1 q2 p1 p2 p3 q3 r1 r2 r3 r4 a0 a1".split()


def signature(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {str(p.relative_to(ROOT)): signature(p) for p in
            sorted((ROOT/"src").glob("*.py"))+[ROOT/"run.sh"]}


def rank_key(item):
    return (item["hits"], item["recall"], item["exact"], -item["seconds"])


def freeze():
    if (OUT/"test_final").exists():
        raise ValueError("Test already started; do not reselect a method")
    compare = json.loads((OUT/"comparison.json").read_text())
    if compare["split"]!="dev":
        raise ValueError("Require dev-only comparison")
    choices = {}
    for name in VARIANTS:
        directory = OUT/("dev_"+name)
        metrics = json.loads((directory/"metrics.json").read_text())
        info = json.loads((directory/"run_info.json").read_text())
        run = compare["runs"][directory.name]
        if (metrics["queries"]!=50 or info["split"]!="dev" or info["mode"]!="coursework"
                or info["method"]!="ir-lab-"+name+"-v2" or metrics["method"]!=info["method"]
                or run["queries"]!=50 or not set(run["status"]) <= {"ok","no_answer"}):
            raise ValueError("Incomplete or failed run: "+name)
        if run["counts"]["hit10"]!=round(metrics["gold_hit_at_10"]*50):
            raise ValueError("Hit counts disagree")
        choices[name]=dict(hits=run["counts"]["hit10"],recall=metrics["evidence_recall_at_10"],
                           exact=run["counts"]["exact"],seconds=metrics["mean_elapsed_seconds"],
                           model=info["model"], results_sha256=signature(directory/"results.jsonl"))
    winner = max(choices, key=lambda name:rank_key(choices[name]))
    config = {"selected":winner, "selection":"dev hits, evidence recall, exact matches, then lower mean time",
              "choices":choices, "code_sha256":sources()}
    with (OUT/"frozen.json").open("x") as f:
        json.dump(config,f,ensure_ascii=False,indent=2)
    print("Frozen method:",winner,choices[winner])


if __name__=="__main__":
    freeze()
