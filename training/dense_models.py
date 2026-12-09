"""Fetch only the tokenizers, configs and safetensors for the dense models."""
import hashlib
import json
import sys
from pathlib import Path

from src.index import ROOT

MODELS = {
    "bge": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    "minilm": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
}
FILES = ["model.safetensors", "tokenizer.json", "config.json"]
BASE = ROOT / ".local/dense-models"


def fetch():
    from huggingface_hub import snapshot_download
    for name, (repo, revision) in MODELS.items():
        snapshot_download(repo_id=repo, revision=revision, token=False,
                          allow_patterns=FILES, local_dir=BASE / name)
        print(f"{repo}@{revision}", flush=True)


def verify(name):
    hashes = json.loads(Path(__file__).with_name("dense_hashes.json").read_text())
    for filename in FILES:
        key = f"{name}/{filename}"
        with (BASE / key).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[key]:
                raise ValueError(f"Incorrect model file: {key}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--download"]:
        fetch()
    for model in MODELS:
        verify(model)
        print(f"{model}: verified")
