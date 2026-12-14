"""Export the fine-tuned model to ONNX and quantize its weights to 8 bits for small-memory CPU serving.

Why: the PyTorch + transformers stack needs ~1 GB of RAM to serve BERT-base; Render's free
instance has 512 MB. ONNX Runtime needs neither torch nor transformers, and 8-bit weights halve
the model again.

Which quantization (chosen on the VALIDATION split; full-precision ONNX = 0.5572 macro F1):
  dynamic INT8, per-tensor         0.5294   (weights + activations in int8: -2.8 pts)
  dynamic INT8, per-channel        0.5396   (-1.8 pts)
  dynamic INT8, FFN layers only    0.5372   (-2.0 pts: activation quantization is the problem)
  weight-only 4-bit (MatMulNBits)  0.5524   (150 MB)
  weight-only 8-bit (MatMulNBits)  0.5567   (192 MB, 99.6% identical predictions)  <- used
Weight-only quantization stores weights in 8 bits but computes in fp32, so BERT's activation
outliers are never squashed. The test-set check is scripts/verify_serving.py --backend onnx.

Run from the project root:  python scripts/export_onnx.py [--upload]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download
import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.main import DEFAULT_MODEL_ID  # noqa: E402

OUT = ROOT / "models" / "onnx"
INPUTS = ["input_ids", "attention_mask", "token_type_ids"]


class _LogitsOnly(torch.nn.Module):
    """Fixed positional signature + a single tensor output, which is what ONNX export wants."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--upload", action="store_true", help="upload onnx/model_int8.onnx to the model repo")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    src = Path(snapshot_download(args.model_id))
    model = AutoModelForSequenceClassification.from_pretrained(src).eval()
    tok = AutoTokenizer.from_pretrained(src)
    sample = tok(["الماتش كان حلو بس التحكيم ظالم جدا", "مبروك"], padding=True, return_tensors="pt")
    args_t = tuple(sample[k] for k in INPUTS)
    # Reference logits BEFORE exporting: tracing leaves the PyTorch model object in a modified
    # state, so a reference computed afterwards is not trustworthy.
    with torch.inference_mode():
        ref = model(**{k: sample[k] for k in INPUTS}).logits.numpy()

    fp32 = OUT / "model.onnx"
    torch.onnx.export(
        _LogitsOnly(model), args_t, str(fp32), input_names=INPUTS, output_names=["logits"],
        dynamic_axes={**{k: {0: "batch", 1: "seq"} for k in INPUTS}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False)
    int8 = OUT / "onnx" / "model_int8.onnx"  # same layout as the Hugging Face repo
    int8.parent.mkdir(exist_ok=True)
    # Weight-only 8-bit, symmetric, one scale per block of 32 weights (see the table above)
    q = MatMulNBitsQuantizer(onnx.load(str(fp32)), bits=8, block_size=32, is_symmetric=True)
    q.process()
    q.model.save_model_to_file(str(int8), use_external_data_format=False)
    for name in ("tokenizer.json", "config.json", "astd_meta.json"):
        shutil.copy(src / name, OUT / name)

    # Sanity check against PyTorch on the sample batch
    import onnxruntime as ort

    feed = {k: sample[k].numpy() for k in INPUTS}
    for path in (fp32, int8):
        out = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(["logits"], feed)[0]
        print(f"{path.name:18s} {path.stat().st_size / 1e6:7.1f} MB   max |logit diff| vs torch {np.abs(out - ref).max():.4f}"
              f"   same argmax: {(out.argmax(1) == ref.argmax(1)).all()}")

    if args.upload:
        HfApi().upload_file(path_or_fileobj=str(int8), path_in_repo="onnx/model_int8.onnx", repo_id=args.model_id,
                            commit_message="Add ONNX export with 8-bit weights (weight-only quantization) for CPU serving")
        print(f"uploaded to {args.model_id}/onnx/model_int8.onnx")


if __name__ == "__main__":
    main()
