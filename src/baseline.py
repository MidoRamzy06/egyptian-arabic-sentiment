"""Step 2: TF-IDF + logistic regression baseline.

Model selection uses the official ASTD validation split only; the test split is
scored once, with the chosen configuration. Run from the project root:

    python -m src.baseline

Writes models/baseline.joblib, reports/baseline.md, reports/figures/baseline_confusion.png
and reports/predictions/baseline_{validation,test}.csv (reused for the BERT comparison).
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from src.data import LABEL_NAMES, LABELS, ROOT, load_processed, normalize_arabic
from src.eda import EGY_MARKERS, md_table
from src.evaluate import compute_metrics, confusion, plot_confusion

MODEL_DIR = ROOT / "models"
REPORT = ROOT / "reports" / "baseline.md"
FIG = ROOT / "reports" / "figures"
PRED_DIR = ROOT / "reports" / "predictions"

# Arabic-letter runs, Latin words, numbers, and emoji/symbols as their own tokens
# (scikit-learn's default pattern drops 1-char tokens and every emoji).
_WORD = re.compile(r"[؀-ۿ]+|[A-Za-z]+|\d+|[\U0001F300-\U0001FAFF☀-➿⭐⭕]")


def word_tokens(text: str) -> list[str]:  # module-level so the pipeline pickles
    return _WORD.findall(text)


def make_vectorizer(kind: str) -> FeatureUnion:
    parts = []
    if kind in ("word", "word+char"):
        parts.append(("word", TfidfVectorizer(
            preprocessor=normalize_arabic, tokenizer=word_tokens, token_pattern=None, lowercase=False,
            ngram_range=(1, 2), min_df=2, sublinear_tf=True)))
    if kind in ("char", "word+char"):
        parts.append(("char", TfidfVectorizer(
            preprocessor=normalize_arabic, analyzer="char_wb", lowercase=False,
            ngram_range=(2, 5), min_df=2, sublinear_tf=True)))
    return FeatureUnion(parts)


FEATURES = ["word", "char", "word+char"]
CS = [0.3, 1, 3, 10, 30]
WEIGHTS = [None, "balanced"]


_HAS_ALPHA = "alpha" in LogisticRegression().get_params()


def _fit_one(X, y, C, cw):
    # sklearn >= 1.10 replaced C with alpha = 1/C (same objective); older versions
    # (e.g. on Colab) only know C. The grid is reported as C either way.
    reg = {"alpha": 1 / C} if _HAS_ALPHA else {"C": C}
    return LogisticRegression(class_weight=cw, max_iter=3000, **reg).fit(X, y)


def main() -> None:
    t0 = time.time()
    df = load_processed()
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "validation", "test"))

    # ---- model selection on the validation split ----------------------------
    rows, fitted = [], {}
    for kind in FEATURES:
        vec = make_vectorizer(kind).fit(tr.text)
        Xtr, Xva = vec.transform(tr.text), vec.transform(va.text)
        grid = [(C, cw) for cw in WEIGHTS for C in CS]
        clfs = Parallel(n_jobs=-1)(delayed(_fit_one)(Xtr, tr.label, C, cw) for C, cw in grid)
        for (C, cw), clf in zip(grid, clfs):
            pred = clf.predict(Xva)
            f1 = f1_score(va.label, pred, labels=LABELS, average="macro")
            rows.append({"features": kind, "class_weight": cw or "none", "C": C,
                         "n_features": Xtr.shape[1], "val_macro_f1": f1})
            fitted[(kind, cw or "none", C)] = (vec, clf)
    grid_df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    best = grid_df.iloc[0]
    vec, clf = fitted[(best.features, best.class_weight, best.C)]
    model = Pipeline([("features", vec), ("clf", clf)])

    # ---- evaluate: validation + one-time test -------------------------------
    results, preds = {}, {}
    for name, part in (("validation", va), ("test", te)):
        proba = model.predict_proba(part.text)
        pred = clf.classes_[proba.argmax(1)]
        results[name] = compute_metrics(part.label, pred)
        out = part[["id", "text", "label"]].assign(pred=pred, confidence=proba.max(1))
        for i, c in enumerate(clf.classes_):
            out[f"p_{c}"] = proba[:, i]
        preds[name] = out
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        out.to_csv(PRED_DIR / f"baseline_{name}.csv", index=False, encoding="utf-8")
    plot_confusion(te.label, preds["test"].pred, FIG / "baseline_confusion.png",
                   f"TF-IDF + LR, test set (macro F1 {results['test']['macro_f1']:.3f})")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "baseline.joblib")
    meta = {"config": {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()},
            "validation": results["validation"], "test": results["test"]}
    (MODEL_DIR / "baseline_meta.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")

    write_report(grid_df, results, preds["test"], model, te)
    print(f"best: {dict(best)}")
    r = results["test"]
    print(f"test macro F1 {r['macro_f1']:.3f} (95% CI {r['macro_f1_ci95'][0]:.3f}-{r['macro_f1_ci95'][1]:.3f}), "
          f"accuracy {r['accuracy']:.3f}  [{time.time() - t0:.0f}s]")


def write_report(grid_df, results, test_pred, model, te) -> None:
    md = ["# Step 2 - TF-IDF + logistic regression baseline", ""]

    # Selection table: best C per (features, class_weight)
    sel = (grid_df.loc[grid_df.groupby(["features", "class_weight"]).val_macro_f1.idxmax()]
           .sort_values("val_macro_f1", ascending=False)
           .set_index(["features"]).rename_axis("features"))
    sel = sel[["class_weight", "C", "n_features", "val_macro_f1"]]
    best = grid_df.iloc[0]
    md += ["## Model selection (validation split, macro F1; best C shown per row)", "",
           md_table(sel, floatfmt="{:.3f}"), "",
           f"Chosen: **{best.features}** features, class_weight=**{best.class_weight}**, C=**{best.C}**.", ""]

    # Results
    rows = []
    for name in ("validation", "test"):
        r = results[name]
        lo, hi = r["macro_f1_ci95"]
        rows.append({"split": name, "macro F1": r["macro_f1"], "95% CI": f"{lo:.3f}-{hi:.3f}",
                     "accuracy": r["accuracy"]})
    res = pd.DataFrame(rows).set_index("split")
    pc = pd.DataFrame(results["test"]["per_class"]).T.loc[LABELS]
    pc.index = [f"{l} ({LABEL_NAMES[l]})" for l in pc.index]
    pc.index.name = "class (test)"
    pc["support"] = pc["support"].astype(int)
    md += ["## Results", "", md_table(res, floatfmt="{:.3f}"), "",
           "Majority-class reference (always OBJ): macro F1 0.200, accuracy 0.669.", "",
           md_table(pc, floatfmt="{:.3f}"), "",
           "![confusion matrix](figures/baseline_confusion.png)", ""]

    # ---- Error analysis -----------------------------------------------------
    md += ["## Error analysis (test set)", ""]
    cm = confusion(te.label, test_pred.pred)
    pairs = [(LABELS[i], LABELS[j], cm[i, j]) for i in range(4) for j in range(4) if i != j]
    pairs.sort(key=lambda x: -x[2])
    n_err = int((test_pred.label != test_pred.pred).sum())
    md += [f"{n_err} of {len(test_pred)} test tweets are misclassified. Largest confusions (true -> predicted):", ""]
    md += [f"- {a} -> {b}: {n} ({100 * n / n_err:.0f}% of errors)" for a, b, n in pairs[:6]]
    md.append("")

    # What the model learned
    clf = model.named_steps["clf"]
    names = model.named_steps["features"].get_feature_names_out()
    md += ["### Strongest features per class (largest coefficients)", "",
           "`word__` = word/bigram feature, `char__` = character n-gram (shown with its spaces as `·`).", ""]
    for i, c in enumerate(clf.classes_):
        top = np.argsort(clf.coef_[i])[::-1][:12]
        md.append(f"- **{c}**: " + ", ".join(f"`{names[k].replace(' ', '·')}`" for k in top))
    md.append("")

    # Slices
    tp = test_pred.copy()
    tp["correct"] = tp.label == tp.pred
    tp["n_words"] = tp.text.map(lambda t: len(word_tokens(t)))
    tp["length"] = pd.cut(tp.n_words, [0, 8, 16, 24, 1000], labels=["1-8", "9-16", "17-24", "25+"])
    tp["dialect"] = np.where(tp.text.map(lambda t: bool(EGY_MARKERS & set(normalize_arabic(t).split()))),
                             "has Egyptian marker", "no marker")
    slices = []
    for col in ("length", "dialect"):
        for val, g in tp.groupby(col, observed=True):
            slices.append({"slice": f"{col}: {val}", "tweets": len(g),
                           "macro F1": f1_score(g.label, g.pred, labels=LABELS, average="macro", zero_division=0),
                           "accuracy": g.correct.mean()})
    md += ["### Performance by slice", "", md_table(pd.DataFrame(slices).set_index("slice"), floatfmt="{:.3f}"), "",
           "Macro F1 inside a slice is noisy (few POS/mixed tweets per slice); read it alongside accuracy.", ""]

    # Confidence: are errors low-confidence (fixable by abstaining) or confident (label noise / missing knowledge)?
    tp["conf_bin"] = pd.cut(tp.confidence, [0, 0.5, 0.7, 0.9, 1.0])
    cal = tp.groupby("conf_bin", observed=True).agg(tweets=("correct", "size"), accuracy=("correct", "mean"))
    cal.index = cal.index.astype(str)
    cal.index.name = "model confidence"
    md += ["### Accuracy by model confidence", "", md_table(cal, floatfmt="{:.3f}"), ""]

    # Most confident mistakes for the biggest confusion pairs
    md += ["### Most confident mistakes (top confusion pairs)", ""]
    for a, b, _ in pairs[:4]:
        ex = tp[(tp.label == a) & (tp.pred == b)].nlargest(4, "confidence")
        md.append(f"**true {a} -> predicted {b}**")
        md.append("")
        md += [f"- ({r.confidence:.2f}) {r.text}" for r in ex.itertuples()]
        md.append("")

    REPORT.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
