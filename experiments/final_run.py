"""Run the preselected test configuration once. Never reads test answers."""
import json
from pathlib import Path
import subprocess
import sys
from .freeze import ROOT, sources


def main():
    config = json.loads((ROOT/"output/frozen.json").read_text())
    if config["code_sha256"]!=sources():
        raise ValueError("Frozen code does not match current source tree")
    name=config["selected"]
    out=ROOT/"output/test_final"
    flags = sys.argv[1:]
    if flags not in ([],["--resume"]):
        raise ValueError("Only --resume is supported")
    subprocess.run(["bash","run.sh","test",str(out),name,*flags],cwd=ROOT,check=True)
    info = json.loads((out/"run_info.json").read_text())
    if info["model"]!=config["choices"][name]["model"]:
        raise ValueError("Different model for test")
    subprocess.run([sys.executable,"tests/verify_experiments.py",str(out)],cwd=ROOT,check=True)


if __name__=="__main__":
    main()
