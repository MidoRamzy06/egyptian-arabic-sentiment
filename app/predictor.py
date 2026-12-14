"""Model loading and inference, kept apart from the web layer so it can be tested and swapped.

Two interchangeable backends with the same interface (`model_id`, `labels`, `info()`,
`predict(texts) -> list[dict]`):

  OnnxSentimentPredictor   INT8 ONNX model + `tokenizers`. No torch/transformers; ~4x smaller
                           weights. Used in production (fits a 512 MB instance).
  TorchSentimentPredictor  the original fp32 PyTorch model via transformers. Reference backend.

The API tests use a fake with the same interface, so they need neither.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.text import LABEL_NAMES, clean_text

ONNX_FILE = "onnx/model_int8.onnx"


def _model_dir(model_id: str, files: list[str]) -> Path:
    """A local folder, or the needed files of a Hugging Face model repo (cached)."""
    if Path(model_id).is_dir():
        return Path(model_id)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id, allow_patterns=files))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _results(labels: list[str], cleaned: list[str], probs: np.ndarray) -> list[dict]:
    out = []
    for text, p in zip(cleaned, probs):
        scores = {l: float(v) for l, v in zip(labels, p)}
        best = max(scores, key=scores.get)
        out.append({"label": best, "label_name": LABEL_NAMES.get(best, best), "confidence": scores[best],
                    "probabilities": scores, "cleaned_text": text})
    return out


class _Base:
    backend = "?"

    def _init_meta(self, model_id: str, root: Path):
        self.model_id = model_id
        self.meta = _read_json(root / "astd_meta.json")  # written by the training notebook
        # Training used the shortest length that truncated no ASTD tweet; longer inputs are cut.
        self.max_len = int(self.meta.get("max_len", 128))
        id2label = _read_json(root / "config.json")["id2label"]
        self.labels = [id2label[str(i)] for i in range(len(id2label))]

    def info(self) -> dict:
        keys = ("base_model", "val_macro_f1", "test_macro_f1")
        return {"model_id": self.model_id, "backend": self.backend, "labels": self.labels, "max_len": self.max_len,
                **{k: self.meta[k] for k in keys if k in self.meta}}


class OnnxSentimentPredictor(_Base):
    backend = "onnx-8bit-weights"

    def __init__(self, model_id: str, num_threads: int | None = None, onnx_file: str = ONNX_FILE):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root = _model_dir(model_id, [onnx_file, "tokenizer.json", "config.json", "astd_meta.json"])
        self._init_meta(model_id, root)
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=self.max_len)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
        opts = ort.SessionOptions()
        if num_threads:
            opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False  # return memory after large batches (512 MB instance)
        self.session = ort.InferenceSession(str(root / onnx_file), opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def predict(self, texts: list[str]) -> list[dict]:
        cleaned = [clean_text(t) for t in texts]  # identical to training-time cleaning
        enc = self.tokenizer.encode_batch(cleaned)
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64)}
        logits = self.session.run(["logits"], {k: v for k, v in feed.items() if k in self.inputs})[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return _results(self.labels, cleaned, e / e.sum(axis=1, keepdims=True))


class TorchSentimentPredictor(_Base):
    backend = "torch-fp32"

    def __init__(self, model_id: str, num_threads: int | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if num_threads:
            torch.set_num_threads(num_threads)
        root = _model_dir(model_id, ["*.json", "*.safetensors", "*.txt"])
        self._init_meta(model_id, root)
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(root)
        self.model = AutoModelForSequenceClassification.from_pretrained(root).eval()

    def predict(self, texts: list[str]) -> list[dict]:
        cleaned = [clean_text(t) for t in texts]
        enc = self.tokenizer(cleaned, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
        with self._torch.inference_mode():
            probs = self._torch.softmax(self.model(**enc).logits.float(), dim=-1).numpy()
        return _results(self.labels, cleaned, probs)


BACKENDS = {"onnx": OnnxSentimentPredictor, "torch": TorchSentimentPredictor}
