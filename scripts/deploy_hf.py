"""Publish the model card to the Hugging Face model repo (model weights were uploaded from the
training notebook's Colab session; the ONNX file by scripts/export_onnx.py --upload).

Needs a one-time login with write access:  hf auth login
Run from the project root:  python scripts/deploy_hf.py

(The API itself runs on Render, not on a Hugging Face Space: Docker Spaces need a paid plan.
See render.yaml.)
"""
from __future__ import annotations

from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = "MidoRamzy06/camelbert-astd-sentiment"

if __name__ == "__main__":
    HfApi().upload_file(path_or_fileobj=str(ROOT / "deploy" / "model_card.md"), path_in_repo="README.md",
                        repo_id=MODEL_REPO, commit_message="Update model card")
    print(f"updated https://huggingface.co/{MODEL_REPO}")
