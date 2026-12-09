"""Stage an unmodified copy of course tools with a fully local corpus."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("IR_PROJECT", ROOT.parent / "IR_2026_Project")).resolve()
STAGE = ROOT / ".local/course"


def prepare():
    corpus = Path(os.environ.get("IR_CORPUS", PROJECT / "corpus"))
    (STAGE / "corpus").mkdir(parents=True, exist_ok=True)
    for name in ("ir2026.py", "check_results.py", "evaluate.py", "verify_data.py",
                 "run.py", "DATA_MANIFEST.json", "corpus/documents.jsonl"):
        shutil.copy2(PROJECT / name, STAGE / name)
    for name in ("configs", "datas"):
        shutil.copytree(PROJECT / name, STAGE / name, dirs_exist_ok=True)
    if corpus.resolve() != (STAGE / "corpus").resolve():
        shutil.copytree(corpus / "docs", STAGE / "corpus/docs", dirs_exist_ok=True)
    subprocess.run([sys.executable, str(STAGE / "verify_data.py"), "--full"], check=True)


if __name__ == "__main__":
    prepare()
