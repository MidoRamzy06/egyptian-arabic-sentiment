"""ASTD loading, de-duplication and the processed dataset, shared by every later step.

Text cleaning itself lives in src/text.py (dependency-free, also used by the API).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# Re-exported so existing imports (src.data.clean_text, ...) keep working.
from src.text import LABEL_NAMES, LABELS, clean_text, normalize_arabic  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "ASTD" / "data"
PROCESSED = ROOT / "data" / "processed" / "astd_clean.csv"

SPLITS = ["train", "validation", "test"]


def load_raw(raw_dir: Path = RAW_DIR, balanced: bool = False) -> pd.DataFrame:
    """Read Tweets.txt and attach the official ASTD 4-class split for every row."""
    rows = []
    with open(raw_dir / "Tweets.txt", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            text, label = line.rsplit("\t", 1)
            rows.append((text, label.strip()))
    df = pd.DataFrame(rows, columns=["text_raw", "label"])
    df.index.name = "id"

    kind = "balanced" if balanced else "unbalanced"
    df["split"] = pd.NA
    for split in SPLITS:
        ids = [int(x) for x in (raw_dir / f"4class-{kind}-{split}.txt").read_text().split()]
        df.loc[ids, "split"] = split
    if not balanced:
        assert df["split"].notna().all(), "unbalanced splits should cover every tweet"
    assert set(df["label"]) <= set(LABELS), set(df["label"]) - set(LABELS)
    return df.reset_index()


def build_processed(raw_dir: Path = RAW_DIR, out: Path = PROCESSED) -> pd.DataFrame:
    """Clean text, drop rows that clean to nothing, and remove train/val rows whose
    cleaned text also appears in test (retweets/copies would leak test answers)."""
    df = load_raw(raw_dir)
    df["text"] = df["text_raw"].map(clean_text)
    df["dup_key"] = df["text"].map(normalize_arabic)

    empty = df["text"].str.len() == 0
    test_keys = set(df.loc[df["split"] == "test", "dup_key"])
    leak = (df["split"] != "test") & df["dup_key"].isin(test_keys)
    # Within the training split, keep one copy of each exact duplicate.
    train_dup = (df["split"] == "train") & df.duplicated(["dup_key", "split"], keep="first")

    df["drop_reason"] = ""
    df.loc[train_dup, "drop_reason"] = "duplicate_in_train"
    df.loc[leak, "drop_reason"] = "overlaps_test"
    df.loc[empty, "drop_reason"] = "empty_after_cleaning"

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    return df


def load_processed(path: Path = PROCESSED, include_dropped: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8", keep_default_na=False)
    if not include_dropped:
        df = df[df["drop_reason"] == ""].reset_index(drop=True)
    return df


if __name__ == "__main__":
    d = build_processed()
    print(d.groupby(["split", "drop_reason"]).size())
    print(f"wrote {PROCESSED}")
