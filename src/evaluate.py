"""Evaluation helpers shared by the baseline (Step 2) and the BERT notebook (Step 3).

Headline metric is macro F1: every class counts equally, so a model cannot score
well by predicting OBJ (67% of tweets) for everything.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from src.data import LABEL_NAMES, LABELS

# Single-hue sequential ramp (light -> dark blue); white means "near zero".
_SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
INK, INK_MUTED = "#1f1f1f", "#5c5c5c"


def _encode(y, labels=LABELS) -> np.ndarray:
    idx = {l: i for i, l in enumerate(labels)}
    return np.array([idx[v] for v in y])


def _macro_f1_from_cm(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)  # (tp+fp) + (tp+fn)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1.mean())


def bootstrap_macro_f1(y_true, y_pred, n_boot: int = 2000, seed: int = 0, labels=LABELS) -> tuple[float, float]:
    """95% percentile bootstrap interval for macro F1 (resampling test tweets).
    The test set has only 159 POS tweets, so macro F1 moves by a few points between
    resamples; differences between models smaller than this are not meaningful."""
    t, p, k = _encode(y_true, labels), _encode(y_pred, labels), len(labels)
    rng = np.random.default_rng(seed)
    scores = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(t), len(t))
        cm = np.bincount(t[i] * k + p[i], minlength=k * k).reshape(k, k)
        scores[b] = _macro_f1_from_cm(cm)
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def compute_metrics(y_true, y_pred, labels=LABELS, ci: bool = True) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "per_class": {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, l in enumerate(labels)},
    }
    if ci:
        out["macro_f1_ci95"] = bootstrap_macro_f1(y_true, y_pred, labels=labels)
    return out


def paired_bootstrap_diff(y_true, pred_a, pred_b, n_boot: int = 2000, seed: int = 0,
                          labels=LABELS) -> dict:
    """Macro-F1 difference (a - b) on the same test tweets, resampled jointly.
    Pairing removes the shared 'which tweets happened to be in test' noise, so this is
    much tighter than comparing two separate confidence intervals."""
    t, a, b, k = _encode(y_true, labels), _encode(pred_a, labels), _encode(pred_b, labels), len(labels)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        s = rng.integers(0, len(t), len(t))
        cm_a = np.bincount(t[s] * k + a[s], minlength=k * k).reshape(k, k)
        cm_b = np.bincount(t[s] * k + b[s], minlength=k * k).reshape(k, k)
        diffs[i] = _macro_f1_from_cm(cm_a) - _macro_f1_from_cm(cm_b)
    full = (_macro_f1_from_cm(np.bincount(t * k + a, minlength=k * k).reshape(k, k))
            - _macro_f1_from_cm(np.bincount(t * k + b, minlength=k * k).reshape(k, k)))
    return {"diff": float(full), "ci95": (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))),
            "share_resamples_a_not_better": float((diffs <= 0).mean())}


def confusion(y_true, y_pred, labels=LABELS) -> np.ndarray:
    k = len(labels)
    return np.bincount(_encode(y_true, labels) * k + _encode(y_pred, labels), minlength=k * k).reshape(k, k)


def plot_confusion(y_true, y_pred, path: Path, title: str, labels=LABELS) -> np.ndarray:
    """Counts in each cell; shading and the small % are row-normalized (= recall),
    so the minority classes are as readable as OBJ."""
    cm = confusion(y_true, y_pred, labels)
    rec = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(rec, cmap=_SEQ, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            dark = rec[i, j] > 0.55
            ax.text(j, i - 0.1, f"{cm[i, j]:,}", ha="center", va="center", fontsize=11,
                    color="white" if dark else INK, fontweight="bold" if i == j else "normal")
            ax.text(j, i + 0.22, f"{rec[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if dark else INK_MUTED)
    names = [f"{l}\n({LABEL_NAMES[l]})" for l in labels]
    ax.set_xticks(range(len(labels)), names, fontsize=8, color=INK)
    ax.set_yticks(range(len(labels)), names, fontsize=8, color=INK)
    ax.set_xlabel("predicted", color=INK_MUTED); ax.set_ylabel("true", color=INK_MUTED)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # 2px surface gap between cells
    ax.set_xticks(np.arange(-0.5, len(labels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm
