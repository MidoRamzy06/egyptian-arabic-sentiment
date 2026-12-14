"""Text cleaning and label definitions, with no dependencies beyond the standard library.

Shared by training (src.data, the TF-IDF baseline, the BERT notebook) and by the API,
so a tweet is cleaned exactly the same way at training time and at serving time.

Two cleaning levels on purpose:
  clean_text()       -- light, model-agnostic. Removes noise (URLs, mentions,
                        diacritics, tatweel, elongation) but keeps the spelling
                        of words. This is what both models see.
  normalize_arabic() -- orthographic normalization (alef/yaa/taa-marbuta forms).
                        Helps sparse bag-of-words models; applied inside the
                        TF-IDF pipeline only, so the transformer sees the
                        spelling it was pretrained on.
"""
from __future__ import annotations

import re
import unicodedata

# ASTD's own label names. NEUTRAL in ASTD means *subjective mixed*
# (both positive and negative), not "no sentiment"; OBJ is the no-sentiment class.
LABELS = ["POS", "NEG", "NEUTRAL", "OBJ"]
LABEL_NAMES = {"POS": "positive", "NEG": "negative", "NEUTRAL": "mixed", "OBJ": "objective"}

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_RT = re.compile(r"^\s*RT\b\s*(?:@\w+\s*)?:?\s*", re.IGNORECASE)  # "RT @user: " prefix
_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_ELONGATION = re.compile(r"(.)\1{2,}")  # 3+ repeats -> 2 (keeps the emphasis signal)
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Light cleaning safe for both TF-IDF and transformer models."""
    t = unicodedata.normalize("NFKC", str(text))  # folds Arabic presentation forms
    t = _RT.sub("", t)
    t = _URL.sub(" ", t)
    t = _MENTION.sub(" ", t)
    t = t.replace("#", " ").replace("_", " ")  # hashtags carry words: #يوم_حلو -> يوم حلو
    t = _DIACRITICS.sub("", t)
    t = t.replace(_TATWEEL, "")
    t = _ELONGATION.sub(r"\1\1", t)
    return _SPACES.sub(" ", t).strip()


_ALEF = re.compile(r"[إأآٱ]")


def normalize_arabic(text: str) -> str:
    """Orthographic normalization for sparse models (Egyptian tweets spell these freely)."""
    t = _ALEF.sub("ا", text)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return t
