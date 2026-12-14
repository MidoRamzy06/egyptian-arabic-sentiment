"""Exploratory data analysis for ASTD. Writes reports/eda.md and reports/figures/*.png.

Run from the project root:  python -m src.eda
"""
from __future__ import annotations

import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import LABEL_NAMES, LABELS, ROOT, build_processed, normalize_arabic

REPORT = ROOT / "reports" / "eda.md"
FIG = ROOT / "reports" / "figures"
COLORS = {"POS": "#2a9d8f", "NEG": "#e76f51", "NEUTRAL": "#e9c46a", "OBJ": "#8d99ae"}

EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿⭐⭕‼⁉〰〽]")
PATTERNS = {
    "URL": re.compile(r"https?://|www\."),
    "mention": re.compile(r"@\w+"),
    "hashtag": re.compile(r"#\w+"),
    "retweet (RT)": re.compile(r"^\s*RT\b", re.I),
    "emoji": EMOJI,
    "Latin letters": re.compile(r"[A-Za-z]"),
    "digits": re.compile(r"[0-9٠-٩]"),
    "elongation (3+ repeats)": re.compile(r"(.)\1{2,}"),
    "diacritics": re.compile(r"[ً-ْ]"),
}
# Common Egyptian-dialect function words (absent or rare in MSA).
EGY_MARKERS = {"مش", "ده", "دي", "دا", "عايز", "عاوز", "اوي", "ازاي", "ليه", "فين", "كده", "كدا",
               "بتاع", "احنا", "دلوقتي", "بقي", "اللي", "علشان", "عشان", "مفيش", "ايه", "حاجه", "بس"}
TOKEN = re.compile(r"[؀-ۿ]+|[A-Za-z]+|\d+|" + EMOJI.pattern)


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text)


def md_table(df: pd.DataFrame, floatfmt: str = "{:.1f}") -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
           "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.astype(object).iterrows():  # object dtype keeps ints as ints
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else f"{v:,}" if isinstance(v, (int, np.integer)) else str(v)
                 for v in row]
        out.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(out)


def log_odds(counts: dict[str, Counter], prior_scale: float = 0.01, top: int = 15) -> dict[str, list]:
    """Weighted log-odds ratio with an informative Dirichlet prior (Monroe et al., 2008).
    Finds words over-represented in one class vs. the rest, without being dominated by
    rare words the way raw frequency ratios are."""
    total = sum(counts.values(), Counter())
    a0 = sum(total.values()) * prior_scale
    prior = {w: c * prior_scale for w, c in total.items()}
    result = {}
    for lab, c in counts.items():
        rest = total - c
        n_i, n_j = sum(c.values()), sum(rest.values())
        scores = []
        for w, aw in prior.items():
            yi, yj = c[w], rest[w]
            if yi < 5:
                continue
            d = (np.log((yi + aw) / (n_i + a0 - yi - aw)) - np.log((yj + aw) / (n_j + a0 - yj - aw)))
            var = 1 / (yi + aw) + 1 / (yj + aw)
            scores.append((d / np.sqrt(var), w, yi))
        result[lab] = sorted(scores, reverse=True)[:top]
    return result


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    all_rows = build_processed()
    df = all_rows[all_rows["drop_reason"] == ""].copy()
    md: list[str] = ["# ASTD exploratory data analysis", ""]

    # 1. Size and cleaning outcome
    md += ["## 1. Size and cleaning", "",
           f"- Raw tweets: **{len(all_rows):,}**; after cleaning: **{len(df):,}**",
           "- Rows dropped: " + ", ".join(f"{k}: {v}" for k, v in
                                          all_rows.loc[all_rows.drop_reason != "", "drop_reason"].value_counts().items()),
           ""]

    # 2. Class distribution
    dist = pd.crosstab(df["label"], df["split"]).reindex(LABELS)[["train", "validation", "test"]]
    dist["total"] = dist.sum(axis=1)
    dist["share %"] = 100 * dist["total"] / dist["total"].sum()
    dist.index = [f"{l} ({LABEL_NAMES[l]})" for l in dist.index]
    dist.index.name = "label"
    md += ["## 2. Class distribution", "", md_table(dist), "",
           f"Majority-class baseline (always OBJ): accuracy {dist['share %'].iloc[3]:.1f}%, "
           f"macro F1 {100 * (2 * dist['share %'].iloc[3] / 100 / (1 + dist['share %'].iloc[3] / 100)) / 4:.1f}%.",
           "", "![class distribution](figures/class_distribution.png)", ""]

    fig, ax = plt.subplots(figsize=(7, 3.2))
    shares = df.groupby("split")["label"].value_counts(normalize=True).unstack()[LABELS].loc[["train", "validation", "test"]]
    left = np.zeros(len(shares))
    for lab in LABELS:
        ax.barh(shares.index, shares[lab], left=left, color=COLORS[lab], label=f"{lab} ({LABEL_NAMES[lab]})")
        for i, v in enumerate(shares[lab]):
            if v > 0.05:
                ax.text(left[i] + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=9)
        left += shares[lab].values
    ax.set_xlim(0, 1); ax.invert_yaxis(); ax.set_xlabel("share of tweets")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "class_distribution.png", dpi=150); plt.close(fig)

    # 3. Length
    df["n_tokens"] = df["text"].map(lambda t: len(tokens(t)))
    df["n_chars"] = df["text"].str.len()
    length = df.groupby("label")[["n_tokens", "n_chars"]].describe(percentiles=[0.5, 0.95])
    length = length.loc[LABELS, [("n_tokens", "mean"), ("n_tokens", "50%"), ("n_tokens", "95%"),
                                 ("n_tokens", "max"), ("n_chars", "mean"), ("n_chars", "max")]]
    length.columns = ["tokens mean", "tokens median", "tokens p95", "tokens max", "chars mean", "chars max"]
    length.index.name = "label"
    p99 = np.percentile(df["n_tokens"], 99)
    md += ["## 3. Tweet length (after cleaning)", "", md_table(length), "",
           f"99th percentile overall: {p99:.0f} word tokens. Arabic subword tokenizers typically produce "
           "1.3-1.8 pieces per word, so a transformer max length of 64-128 subwords covers almost every tweet "
           "(checked against the real tokenizer in Step 3).", "",
           "![length by class](figures/length_by_class.png)", ""]

    fig, ax = plt.subplots(figsize=(7, 3.2))
    bins = np.arange(0, df["n_tokens"].max() + 2, 1)
    for lab in LABELS:
        ax.hist(df.loc[df.label == lab, "n_tokens"], bins=bins, density=True, histtype="step",
                linewidth=1.6, color=COLORS[lab], label=f"{lab} ({LABEL_NAMES[lab]})")
    ax.set_xlabel("word tokens per tweet"); ax.set_ylabel("density")
    ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "length_by_class.png", dpi=150); plt.close(fig)

    # 4. Noise / signal markers in RAW text, by class
    noise = pd.DataFrame({name: df.groupby("label")["text_raw"].apply(lambda s, p=p: 100 * s.map(lambda t: bool(p.search(t))).mean())
                          for name, p in PATTERNS.items()}).T[LABELS]
    noise.index.name = "% of tweets containing"
    md += ["## 4. What's in the raw text (% of tweets per class)", "", md_table(noise), ""]

    emoji_by_class = {lab: Counter(e for t in df.loc[df.label == lab, "text"] for e in EMOJI.findall(t))
                      for lab in LABELS}
    md += ["Most common emoji per class:", ""]
    for lab in LABELS:
        md.append(f"- **{lab}**: " + " ".join(f"{e}×{c}" for e, c in emoji_by_class[lab].most_common(8)))
    md.append("")

    # 5. Dialect check
    df["egy"] = df["text"].map(lambda t: bool(EGY_MARKERS & set(normalize_arabic(t).split())))
    egy = (100 * df.groupby("label")["egy"].mean()).reindex(LABELS)
    md += ["## 5. Is it really Egyptian dialect?", "",
           f"Share of tweets with at least one common Egyptian function word ({', '.join(sorted(EGY_MARKERS))}): "
           f"**{100 * df['egy'].mean():.1f}%** overall; by class: "
           + ", ".join(f"{l} {v:.0f}%" for l, v in egy.items()) + ".", ""]

    # 6. Vocabulary and OOV
    tr = df[df.split == "train"]
    rows = []
    for name, f in [("light clean only", lambda t: t), ("+ orthographic normalization", normalize_arabic)]:
        vocab = Counter(w for t in tr["text"] for w in tokens(f(t)))
        test_toks = [w for t in df.loc[df.split == "test", "text"] for w in tokens(f(t))]
        oov = 100 * np.mean([w not in vocab for w in test_toks])
        rows.append((name, len(vocab), sum(c == 1 for c in vocab.values()), oov))
    vocab_df = pd.DataFrame(rows, columns=["text form", "train vocab", "hapax (freq 1)", "test OOV token %"]).set_index("text form")
    md += ["## 6. Vocabulary sparsity", "", md_table(vocab_df), ""]

    # 7. Distinctive words per class
    counts = {lab: Counter(w for t in tr.loc[tr.label == lab, "text"] for w in tokens(normalize_arabic(t)))
              for lab in LABELS}
    lo = log_odds(counts)
    md += ["## 7. Most distinctive words per class (train, log-odds with Dirichlet prior)", ""]
    for lab in LABELS:
        md.append(f"- **{lab} ({LABEL_NAMES[lab]})**: " + "، ".join(f"{w} ({n})" for _, w, n in lo[lab]))
    md.append("")

    # 8. Examples
    md += ["## 8. Random examples (train, cleaned text)", ""]
    for lab in LABELS:
        md.append(f"**{lab} ({LABEL_NAMES[lab]})**")
        md.append("")
        for t in tr.loc[tr.label == lab, "text"].sample(4, random_state=7):
            md.append(f"- {t}")
        md.append("")

    REPORT.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
