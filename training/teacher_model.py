"""Download only public MLX model files at the pinned course experiment revision."""
from pathlib import Path
from huggingface_hub import snapshot_download

REPO = "mlx-community/Qwen2.5-7B-Instruct-4bit"
REV = "c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed"

if __name__ == "__main__":
    snapshot_download(REPO, revision=REV, local_dir=Path(__file__).resolve().parents[1] / ".local/teacher",
                      token=False, allow_patterns=["*.json", "*.txt", "model.safetensors"])
