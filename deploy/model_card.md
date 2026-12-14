---
language: ar
license: apache-2.0
base_model: CAMeL-Lab/bert-base-arabic-camelbert-mix
pipeline_tag: text-classification
tags:
  - arabic
  - egyptian-arabic
  - sentiment-analysis
  - camelbert
  - tweets
metrics:
  - f1
model-index:
  - name: camelbert-astd-sentiment
    results:
      - task:
          type: text-classification
          name: Sentiment classification (4 classes)
        dataset:
          name: ASTD (Arabic Sentiment Tweets Dataset), official unbalanced test split
          type: astd
        metrics:
          - type: f1
            name: Macro F1
            value: 0.538
          - type: accuracy
            name: Accuracy
            value: 0.656
---

# CAMeLBERT fine-tuned for Egyptian Arabic tweet sentiment (ASTD)

Classifies an Arabic tweet as **positive**, **negative**, **mixed** (both) or **objective** (no opinion).
[CAMeLBERT-Mix](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-mix) fine-tuned on the
[ASTD](https://github.com/mahmoudnabil/ASTD) dataset of ~10K Egyptian tweets.

- **Live demo + API:** [egyptian-arabic-sentiment.onrender.com](https://egyptian-arabic-sentiment.onrender.com) (free instance: the first request after idle can take a minute)
- **Code, notebook and full evaluation:** [github.com/MidoRamzy06/egyptian-arabic-sentiment](https://github.com/MidoRamzy06/egyptian-arabic-sentiment)

## Results (ASTD test set, 1,999 tweets, evaluated once)

| model | macro F1 | 95% CI | accuracy |
|---|---|---|---|
| majority class (always "objective") | 0.200 | | 0.669 |
| TF-IDF char n-grams + logistic regression | 0.443 | 0.416-0.468 | 0.595 |
| **this model** | **0.538** | 0.511-0.564 | 0.656 |

+9.5 macro-F1 points over the baseline (paired bootstrap 95% CI +6.5 to +12.6).
Per class F1: positive 0.50, negative 0.55, mixed 0.33, objective 0.77.

Macro F1 is the headline metric because the classes are imbalanced (67% objective): it weighs
each class equally, so always predicting "objective" scores only 0.20.

## Labels

| id | label | meaning |
|---|---|---|
| 0 | `POS` | positive opinion |
| 1 | `NEG` | negative opinion |
| 2 | `NEUTRAL` | **mixed** opinion, both positive and negative (ASTD's name for it) |
| 3 | `OBJ` | objective: no opinion (news, facts) |

## Usage

```python
from transformers import pipeline

clf = pipeline("text-classification", model="MidoRamzy06/camelbert-astd-sentiment", top_k=None)
clf("الماتش كان حلو بس التحكيم ظالم جدا")
```

Training used light cleaning: links, @mentions, `RT` prefixes, diacritics and tatweel removed,
hashtags split into words, letters repeated 3+ times cut to 2. For results that match the
evaluation, apply the same `clean_text` from
[`src/text.py`](https://github.com/MidoRamzy06/egyptian-arabic-sentiment/blob/main/src/text.py)
first (the API does this for you).

## ONNX version (used by the live API)

`onnx/model_int8.onnx`: the same model exported to ONNX with **8-bit weights** (weight-only quantization,
block size 32), 192 MB instead of 437 MB, runnable with ONNX Runtime and no PyTorch. Test macro F1 0.538,
identical predictions on 99.8% of test tweets. Plain dynamic INT8 (weights and activations) lost 1.8-2.8 points
on validation, so it was not used.

## Training

- Base: `CAMeL-Lab/bert-base-arabic-camelbert-mix`, chosen over CAMeLBERT-DA by mean validation
  macro F1 across 3 seeds (0.549 vs 0.541: practically a tie).
- Data: ASTD official 4-class unbalanced split. Train 5,997 / validation 1,997 / test 1,999 after
  removing duplicates and train/validation copies of test tweets.
- Cross-entropy with balanced class weights, AdamW lr 3e-5, 10% warmup + linear decay, batch 32,
  max length 64 (no tweet truncated), fp16 on a Colab T4.
- Up to 5 epochs; the epoch with the best validation macro F1 was kept (epoch 2 for this seed).

## Limitations

- **Domain:** ASTD is 2013-era Egyptian political and news tweets. Product, restaurant or service
  reviews are out of domain and get less reliable predictions.
- **Mixed opinions are hard:** F1 0.33; a third of mixed tweets are predicted as negative.
- **Label noise:** in ~2% of test tweets both this model and the TF-IDF baseline confidently agree
  against the gold label, and most of those look mislabelled. The objective/subjective boundary
  in ASTD is inconsistently annotated, which caps any model's score.
- **Over-predicts minority classes** (a consequence of class weighting, chosen to maximise macro F1).
- **Confidence:** accuracy is ~39% when the top probability is below 0.5 and ~79% at 0.7-0.9.
  Treat low-confidence predictions as "unsure".

## Citation

ASTD: Mahmoud Nabil, Mohamed Aly, Amir Atiya. *ASTD: Arabic Sentiment Tweets Dataset.* EMNLP 2015.
(Dataset released under GPL-2.0.)

CAMeLBERT: Go Inoue, Bashar Alhafni, Nurpeiis Baimukan, Houda Bouamor, Nizar Habash. *The Interplay
of Variant, Size, and Task Type in Arabic Pre-trained Language Models.* WANLP 2021.
