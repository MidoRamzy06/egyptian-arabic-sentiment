"""Serving-parity check: run the *API's* inference code over the ASTD test set and compare
with the predictions made in the training notebook.

Catches training/serving skew (different cleaning, max length, label order, a wrong model
upload). Run from the project root:

    python scripts/verify_serving.py [--backend onnx|torch] [--model-id ID]

The torch backend must match the notebook exactly (same weights, fp32 vs fp16 aside). The ONNX
INT8 backend is allowed a small, measured accuracy cost.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from app.main import DEFAULT_MODEL_ID  # noqa: E402
from app.predictor import BACKENDS  # noqa: E402
from src.data import LABELS, ROOT, load_processed  # noqa: E402


def main(model_id: str, backend: str) -> int:
    test = load_processed().query("split == 'test'").reset_index(drop=True)
    ref = pd.read_csv(ROOT / "reports" / "predictions" / "bert_test.csv", encoding="utf-8")
    ref = test[["id"]].merge(ref, on="id", how="left")
    assert ref.bert.notna().all(), "reference predictions do not cover the test set"

    t0 = time.perf_counter()
    pred = BACKENDS[backend](model_id, num_threads=4)
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = [p for i in range(0, len(test), 64) for p in pred.predict(test.text_raw[i:i + 64].tolist())]
    infer_s = time.perf_counter() - t0

    served = [p["label"] for p in out]
    conf = pd.Series([p["confidence"] for p in out])
    agree = (pd.Series(served) == ref.bert).mean()
    f1_served = f1_score(test.label, served, labels=LABELS, average="macro")
    f1_ref = f1_score(test.label, ref.bert, labels=LABELS, average="macro")
    max_conf_gap = (conf - ref.bert_conf).abs().max()

    import psutil

    rss = psutil.Process(os.getpid()).memory_info().rss / 1e6
    print(f"model: {model_id} [{pred.backend}]  process memory after inference: {rss:.0f} MB")
    print(f"  (load {load_s:.1f}s, {1000 * infer_s / len(test):.1f} ms/tweet on CPU, batch 64)")
    print(f"test macro F1  served {f1_served:.4f}  vs notebook {f1_ref:.4f}")
    print(f"label agreement with notebook: {100 * agree:.2f}%  |  max confidence difference {max_conf_gap:.4f}")
    # The notebook ran in fp16 on a GPU, the API in fp32 on CPU: tiny numeric differences can flip
    # a handful of near-tied tweets, nothing more.
    if backend == "torch":
        ok = agree >= 0.995 and abs(f1_served - f1_ref) < 0.005
    else:  # quantized: accept at most 1 macro-F1 point of loss
        ok = f1_ref - f1_served < 0.01
    print("PASS" if ok else "FAIL: serving does not reproduce training")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="onnx")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    a = ap.parse_args()
    sys.exit(main(a.model_id, a.backend))
