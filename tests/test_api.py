"""API ir metrikų testai. Paleidimas: pytest"""
import random

import numpy as np
from fastapi.testclient import TestClient

from app.evaluation import add_noise, compute_metrics
from app.main import create_app
from tests.fake_model import FakeModel

client = TestClient(create_app(FakeModel()))


def test_metrics_known_values():
    # 2 TP, 1 FN, 1 FP, 2 TN -> viskas lygu 2/3
    m = compute_metrics([1, 1, 1, 0, 0, 0], np.array([.9, .8, .2, .7, .1, .3]), 0.5)
    assert m["confusion"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    for k in ("accuracy", "precision", "recall", "f1"):
        assert abs(m[k] - 2 / 3) < 1e-9
    assert abs(m["roc_auc"] - 7 / 9) < 1e-9


def test_noise():
    assert add_noise("hello world", 0, random.Random(1)) == "hello world"
    assert add_noise("hello world, this is a test", 0.5, random.Random(1)) != "hello world, this is a test"


def test_info_and_predict():
    info = client.get("/api/info").json()
    assert any(d["id"] == "hard" for d in info["datasets"])
    r = client.post("/api/predict", json={"texts": ["I love it", "Terrible and broken"]}).json()
    assert [i["label"] for i in r["items"]] == ["POSITIVE", "NEGATIVE"]


def test_evaluate_threshold_changes_recall():
    low = client.post("/api/evaluate", json={"dataset": "hard", "n": 40, "threshold": 0.1}).json()
    high = client.post("/api/evaluate", json={"dataset": "hard", "n": 40, "threshold": 0.9}).json()
    assert low["n"] == 40 and low["recall"] >= high["recall"]
    assert low["roc_auc"] == high["roc_auc"]          # AUC nepriklauso nuo slenksčio
    assert "roc" in low and "errors" in low


def test_sweep_and_validation():
    r = client.post("/api/sweep", json={"param": "noise", "values": [0, 0.2],
                                        "base": {"dataset": "hard", "n": 40}}).json()
    assert len(r["rows"]) == 2
    assert client.post("/api/evaluate", json={"dataset": "nera"}).status_code == 404
    assert client.post("/api/evaluate", json={"dataset": "hard", "threshold": 2}).status_code == 422
