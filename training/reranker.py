"""Fetch and verify the public MLX checkpoint, without sending queries."""
import hashlib
import json
from pathlib import Path
import sys

REPO = 'mlx-community/Qwen3-Reranker-0.6B-4bit'
REV = '5f324548f1d20c2b5a450f126fc6ef2fb1126524'
FOLDER = Path(__file__).resolve().parents[1]/'.local/qwen3-reranker'


def verify(download=False):
    hashes = json.loads(Path(__file__).with_name('reranker_hashes.json').read_text())
    if download:
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, revision=REV, local_dir=FOLDER, allow_patterns=list(hashes),token=False)
    for name,expected in hashes.items():
        path = FOLDER/name
        if len(expected)==64:
            with path.open('rb') as f:
                actual = hashlib.file_digest(f,'sha256').hexdigest()
        else:
            actual = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode()+path.read_bytes()).hexdigest()
        if actual!=expected:
            raise ValueError(name)
    return FOLDER


if __name__=='__main__':
    print(verify('--download' in sys.argv))
