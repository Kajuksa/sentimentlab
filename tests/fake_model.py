"""Netikras modelis testams – leidžia tikrinti API be PyTorch ir be modelio svorių."""
import numpy as np

from app.model import Prediction

POSITIVE = ("love", "perfect", "best", "impress", "worth", "polite", "enjoy", "simple", "early")
NEGATIVE = ("broken", "terrible", "disaster", "useless", "lost", "worst", "delay", "not good")


class FakeModel:
    def info(self):
        return {"model_id": "fake/keyword-model", "type": "testinis", "parameters": 0,
                "labels": ["NEGATIVE", "POSITIVE"], "device": "CPU"}

    def predict_proba(self, texts, max_length=128, batch_size=16, quantized=False):
        scores = []
        for t in texts:
            t = t.lower()[: max_length * 5]
            s = sum(w in t for w in POSITIVE) - sum(w in t for w in NEGATIVE)
            scores.append(1 / (1 + np.exp(-1.5 * s + 0.1)))
        return Prediction(np.array(scores), 0.002 * len(texts))
