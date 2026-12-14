"""API contract tests. A fake predictor stands in for the model: no torch, no download, ~1s."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import MAX_BATCH, MAX_CHARS, create_app
from src.text import LABEL_NAMES, LABELS, clean_text


class FakePredictor:
    model_id = "fake/model"
    labels = LABELS

    def __init__(self, top_prob: float = 0.7):
        self.top_prob = top_prob
        self.calls: list[list[str]] = []

    def info(self) -> dict:
        return {"model_id": self.model_id, "labels": self.labels, "max_len": 64}

    def predict(self, texts):
        self.calls.append(texts)
        rest = (1 - self.top_prob) / 3
        probs = {"POS": self.top_prob, "NEG": rest, "NEUTRAL": rest, "OBJ": rest}
        return [{"label": "POS", "label_name": LABEL_NAMES["POS"], "confidence": self.top_prob,
                 "probabilities": dict(probs), "cleaned_text": clean_text(t)} for t in texts]


@pytest.fixture
def fake():
    return FakePredictor()


@pytest.fixture
def client(fake):
    with TestClient(create_app(predictor=fake)) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["labels"] == LABELS


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Egyptian Arabic Sentiment" in r.text


def test_predict_shape(client):
    r = client.post("/predict", json={"text": "الفيلم ده جميل جدا"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in LABELS and body["label_name"] == LABEL_NAMES[body["label"]]
    assert set(body["probabilities"]) == set(LABELS)
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-6
    assert body["model_id"] == "fake/model" and body["latency_ms"] >= 0
    assert body["low_confidence"] is False


def test_low_confidence_flag():
    with TestClient(create_app(predictor=FakePredictor(top_prob=0.4))) as c:
        assert c.post("/predict", json={"text": "مش عارف"}).json()["low_confidence"] is True


def test_text_is_cleaned_before_model(client, fake):
    r = client.post("/predict", json={"text": "@someone شوف ده https://t.co/x #يوم_حلو"})
    assert r.json()["cleaned_text"] == "شوف ده يوم حلو"


def test_batch(client, fake):
    texts = ["حلو", "وحش", "عادي"]
    r = client.post("/predict/batch", json={"texts": texts})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 3
    assert fake.calls == [texts]  # one model call for the whole batch


@pytest.mark.parametrize("payload", [
    {"text": ""},
    {"text": "ا" * (MAX_CHARS + 1)},
    {"wrong_field": "حلو"},
])
def test_predict_rejects_bad_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_batch_limits(client):
    assert client.post("/predict/batch", json={"texts": []}).status_code == 422
    assert client.post("/predict/batch", json={"texts": ["حلو"] * (MAX_BATCH + 1)}).status_code == 422


def test_text_empty_after_cleaning_is_rejected(client, fake):
    r = client.post("/predict", json={"text": "https://t.co/abc @user"})
    assert r.status_code == 422 and "empty after" in r.json()["detail"]
    assert fake.calls == []  # never reaches the model
