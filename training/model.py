"""Fetch the public model only on explicit request, then verify all local files."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".local/model"
REPO = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
REVISION = "8b403126fc14f14cfc99bb4cfa72ecbc129ea677"


def check(download=False):
    hashes = json.loads(Path(__file__).with_name("model_hashes.json").read_text())
    if download:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=REPO, revision=REVISION, local_dir=MODEL,
                          allow_patterns=list(hashes), token=False)
    for name, expected in hashes.items():
        with (MODEL / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Incorrect file: {name}")
    print(f"{REPO}@{REVISION}: {len(hashes)} files verified")


if __name__ == "__main__":
    check(sys.argv[1:] == ["--download"])
