# Egyptian Arabic Sentiment Classifier

End-to-end NLP project: classify Egyptian Arabic tweets as **positive, negative, mixed or objective**.
From raw data to a deployed, tested API, built around a fine-tuned **CAMeLBERT** model.

**[Live demo](https://egyptian-arabic-sentiment.onrender.com)** · **[API docs](https://egyptian-arabic-sentiment.onrender.com/docs)** · **[Model on Hugging Face](https://huggingface.co/MidoRamzy06/camelbert-astd-sentiment)** · **[Training notebook](notebooks/03_camelbert_finetune.ipynb)**

| Model (ASTD test set, 1,999 tweets) | Macro F1 | 95% CI | Accuracy |
|---|---|---|---|
| Majority class (always "objective") | 0.200 | | 0.669 |
| TF-IDF character n-grams + logistic regression | 0.443 | 0.416-0.468 | 0.595 |
| **CAMeLBERT-Mix, fine-tuned** | **0.538** | 0.511-0.564 | 0.656 |
| CAMeLBERT, ONNX with 8-bit weights (what the API serves) | 0.538 | | 0.657 |

Fine-tuning beats the classical baseline by **+9.5 macro-F1 points** (paired bootstrap 95% CI +6.5 to +12.6).

<p align="center"><img src="reports/figures/bert_confusion.png" width="440" alt="Confusion matrix of the fine-tuned model on the test set"></p>

## Pipeline

```mermaid
flowchart LR
    A[ASTD tweets<br/>10,006] --> B[Clean + de-duplicate<br/>src/data.py, src/text.py]
    B --> C[EDA<br/>reports/eda.md]
    B --> D[TF-IDF + LR baseline<br/>src/baseline.py]
    B --> E[CAMeLBERT fine-tuning<br/>Colab notebook]
    D --> F[Evaluation + error analysis<br/>macro F1, bootstrap CIs]
    E --> F
    E --> G[Hugging Face Hub<br/>model + card]
    G --> H[ONNX export + INT8<br/>scripts/export_onnx.py]
    H --> I[FastAPI in Docker<br/>app/]
    I --> J[Render<br/>auto-deploy from GitHub]
```

## What's in it, and why

**1. Data and EDA** ([`reports/eda.md`](reports/eda.md))
- ASTD: ~10K Egyptian tweets with official train/validation/test splits. 67% are objective, only 8% positive
  and 8% mixed, so the headline metric is **macro F1**, which weighs every class equally.
- Light cleaning shared by training and serving (links, mentions, diacritics, elongation). Orthographic
  normalization is applied only for the TF-IDF model, so BERT sees the spelling it was pretrained on.
- Removed 13 exact duplicates, including train/validation copies of test tweets that would leak answers.

**2. Baseline** ([`reports/baseline.md`](reports/baseline.md))
- 30 configurations compared on validation; **character 2-5-grams** won (Arabic attaches prefixes to words,
  and 19% of test words never appear in training). Balanced class weights added ~4 macro-F1 points.

**3. Fine-tuned CAMeLBERT** ([`reports/bert.md`](reports/bert.md), [notebook](notebooks/03_camelbert_finetune.ipynb))
- CAMeLBERT-DA (dialectal) vs CAMeLBERT-Mix, **3 seeds each**, chosen on validation only; test scored once.
- Weighted cross-entropy, best epoch kept by validation macro F1 (validation peaked at epoch 2-3 while
  training loss kept falling).

**4. Error analysis** (full version in [`reports/bert.md`](reports/bert.md))
- The biggest gains are on long tweets (accuracy 0.35 → 0.53) and dialect-heavy tweets (macro F1 0.38 → 0.50).
- **60% of the remaining errors** are objective tweets predicted as opinionated, many of which do express
  opinions: the objective/subjective boundary in ASTD is inconsistently labelled.
- In ~2% of test tweets both models confidently agree *against* the gold label, and most of those look
  mislabelled, which caps any model's score on this dataset.
- Mixed opinions remain hardest (F1 0.33): a third are read as purely negative.

**5. Serving** ([`app/`](app/))
- **FastAPI**: `POST /predict`, `POST /predict/batch`, `GET /health`, demo page at `/`, OpenAPI docs at `/docs`.
  Input validation, low-confidence flag, latency in each response, no tweet text in logs.
- **ONNX + 8-bit weight quantization** ([`scripts/export_onnx.py`](scripts/export_onnx.py)): PyTorch needs ~1 GB of RAM
  to serve BERT-base; the free Render instance has 512 MB. The model runs on ONNX Runtime with no PyTorch, and
  its weights are stored in 8 bits (437 MB → 192 MB). Plain dynamic INT8 cost 1.8-2.8 macro-F1 points on validation,
  because quantizing BERT's activations hurts; **weight-only** 8-bit was lossless (test macro F1 0.538, 99.8% of
  predictions identical). Measured server memory: ~300 MB at startup, 308 MB peak under load.
- **Serving-parity check** ([`scripts/verify_serving.py`](scripts/verify_serving.py)): runs the API's own
  inference code over the whole test set and compares with the notebook's predictions, to catch
  training/serving skew. The fp32 path reproduces the notebook on 100% of test tweets.
- **21 tests** ([`tests/`](tests/)) for the API contract and text cleaning, with a fake model (no download).
  They caught a real cleaning bug on retweet prefixes.
- **Docker** image without PyTorch; **Render** Blueprint ([`render.yaml`](render.yaml)) redeploys on every push.

## Try the API

```bash
curl -X POST https://egyptian-arabic-sentiment.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "الماتش كان حلو بس التحكيم ظالم جدا"}'
```

```json
{"label": "NEUTRAL", "label_name": "mixed", "confidence": 0.44, "low_confidence": true,
 "probabilities": {"POS": 0.26, "NEG": 0.27, "NEUTRAL": 0.44, "OBJ": 0.03}, "...": "..."}
```

The free instance sleeps when idle, so the first request after a while can take up to a minute.

## Run it yourself

```bash
python -m venv .venv && .venv\Scripts\activate          # Windows (source .venv/bin/activate elsewhere)
pip install -r requirements.txt -r app/requirements.txt pytest httpx
git clone --depth 1 https://github.com/mahmoudnabil/ASTD data/raw/ASTD

python -m src.eda                  # Step 1: clean data + EDA report
python -m src.baseline             # Step 2: TF-IDF baseline (~30 s)
# Step 3: open notebooks/03_camelbert_finetune.ipynb in Colab with a T4 GPU (~20 min)
pytest                             # tests
uvicorn app.main:app --port 7860   # API with the published model -> http://127.0.0.1:7860
```

## Repository layout

```
src/        text cleaning, data loading, EDA, baseline, evaluation helpers
notebooks/  CAMeLBERT fine-tuning notebook: the executed Colab run, with outputs (source: the .py file)
app/        FastAPI service, ONNX/PyTorch predictors, demo page
scripts/    ONNX export, serving-parity check, Hugging Face publishing
tests/      API and text-cleaning tests
reports/    EDA, baseline and BERT reports, figures, metrics
```

## Limitations and next steps

- **Domain:** ASTD is 2013-era political and news tweets; product or service reviews are out of domain.
- **Next:** tune per-class decision thresholds on validation (the class-weighted model over-predicts minority
  classes), ensemble the 3 seeds, re-annotate the noisiest labels, and add more recent Egyptian data.

## Data and credits

- ASTD: Nabil, Aly and Atiya, *ASTD: Arabic Sentiment Tweets Dataset*, EMNLP 2015 ([GitHub](https://github.com/mahmoudnabil/ASTD), GPL-2.0).
  The dataset is not redistributed here; the pipeline downloads it.
- CAMeLBERT: Inoue et al., *The Interplay of Variant, Size, and Task Type in Arabic Pre-trained Language Models*, WANLP 2021.

---
Mohamed Ramzy · [LinkedIn](https://linkedin.com/in/mohamed-ramzy-a45978308) · [GitHub](https://github.com/MidoRamzy06) · [Hugging Face](https://huggingface.co/MidoRamzy06)
