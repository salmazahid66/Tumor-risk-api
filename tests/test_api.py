import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def examples(client):
    return client.get("/meta").json()["examples"]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Tumor" in r.text


def test_meta_has_metrics(client):
    meta = client.get("/meta").json()
    assert meta["test_metrics"]["roc_auc"] > 0.95
    assert len(meta["features"]) == 10


def test_typical_benign_scores_low(client, examples):
    r = client.post("/predict", json=examples["typical_benign"]).json()
    assert r["label"] == "benign" and r["probability_malignant"] < 0.5


def test_typical_malignant_scores_high(client, examples):
    r = client.post("/predict", json=examples["typical_malignant"]).json()
    assert r["label"] == "malignant" and r["probability_malignant"] > 0.5


def test_rejects_invalid_input(client, examples):
    bad = dict(examples["typical_benign"], mean_radius=-3)
    assert client.post("/predict", json=bad).status_code == 422


def test_rejects_missing_field(client, examples):
    bad = dict(examples["typical_benign"])
    bad.pop("mean_area")
    assert client.post("/predict", json=bad).status_code == 422
