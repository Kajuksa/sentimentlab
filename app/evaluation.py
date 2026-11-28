"""Modelio testavimas ir vertinimas (III lab. darbas).

Vertinimo karkasas: scikit-learn (sklearn.metrics).
Penkios metrikos: Accuracy, Precision, Recall, F1, ROC-AUC.
Papildomai: klaidų matrica, ROC kreivė, vėlinimas (latency).
"""
from __future__ import annotations

import csv
import random
import string
from collections import OrderedDict
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Testavimo duomenų rinkiniai: failas -> aprašas, rodomas puslapyje
DATASETS = {
    "sst2": ("sst2_validation.csv", "SST-2 (validation) – trumpi filmų recenzijų sakiniai, modelio „namų“ sritis"),
    "imdb": ("imdb_test_sample.csv", "IMDb (test imtis) – ilgos filmų recenzijos"),
    "hard": ("hard_cases.csv", "Sudėtingi atvejai – ranka rašyti atsiliepimai (neigimas, sarkazmas, mišrūs)"),
}


def available_datasets() -> list[dict]:
    """Grąžina tik tuos rinkinius, kurių failai realiai yra data/ kataloge."""
    result = []
    for key, (fname, desc) in DATASETS.items():
        path = DATA_DIR / fname
        if path.exists():
            result.append({"id": key, "description": desc, "size": len(_read(key)[0])})
    return result


_file_cache: dict[str, tuple[list[str], list[int]]] = {}


def _read(dataset: str) -> tuple[list[str], list[int]]:
    """Nuskaito CSV (stulpeliai: text,label; label 1 = teigiamas, 0 = neigiamas)."""
    if dataset not in _file_cache:
        with open(DATA_DIR / DATASETS[dataset][0], newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        _file_cache[dataset] = ([r["text"] for r in rows], [int(r["label"]) for r in rows])
    return _file_cache[dataset]


def load_sample(dataset: str, n: int, seed: int) -> tuple[list[str], list[int]]:
    """Atsitiktinė (bet atkartojama pagal seed) n įrašų imtis iš rinkinio."""
    texts, labels = _read(dataset)
    idx = list(range(len(texts)))
    random.Random(seed).shuffle(idx)
    idx = idx[:min(n, len(idx))]
    return [texts[i] for i in idx], [labels[i] for i in idx]


def add_noise(text: str, level: float, rng: random.Random) -> str:
    """Įveda rašybos klaidų: kiekviena raidė su tikimybe `level`
    sukeičiama su kaimyne, ištrinama arba pakeičiama kita raide.
    Naudojama modelio atsparumui (robustness) tikrinti."""
    if level <= 0:
        return text
    chars = list(text)
    i = 0
    while i < len(chars):
        if chars[i].isalpha() and rng.random() < level:
            op = rng.choice(("swap", "delete", "replace"))
            if op == "swap" and i + 1 < len(chars):
                chars[i], chars[i + 1] = chars[i + 1], chars[i]
                i += 1
            elif op == "delete":
                del chars[i]
                continue
            else:
                chars[i] = rng.choice(string.ascii_lowercase)
        i += 1
    return "".join(chars)


def compute_metrics(labels: list[int], proba: np.ndarray, threshold: float) -> dict:
    """Apskaičiuoja 5 metrikas + klaidų matricą iš tikimybių ir slenksčio."""
    y = np.asarray(labels)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both_classes = len(set(labels)) == 2
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        # ROC-AUC nepriklauso nuo slenksčio; neapibrėžta, jei imtyje tik viena klasė
        "roc_auc": float(roc_auc_score(y, proba)) if both_classes else None,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


class Evaluator:
    """Paleidžia modelį ant testavimo imties ir skaičiuoja metrikas.

    Modelio išvestys kešuojamos pagal parametrus, todėl keičiant vien
    slenkstį (threshold) rezultatas perskaičiuojamas akimirksniu."""

    def __init__(self, model, cache_size: int = 32):
        self.model = model
        self._cache: OrderedDict[tuple, dict] = OrderedDict()
        self._cache_size = cache_size

    def _infer(self, dataset: str, n: int, seed: int, max_length: int,
               noise: float, quantized: bool, batch_size: int) -> dict:
        key = (dataset, n, seed, max_length, round(noise, 4), quantized, batch_size)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        texts, labels = load_sample(dataset, n, seed)
        rng = random.Random(seed)
        texts = [add_noise(t, noise, rng) for t in texts]
        pred = self.model.predict_proba(texts, max_length=max_length,
                                        batch_size=batch_size, quantized=quantized)
        entry = {"texts": texts, "labels": labels, "proba": pred.proba, "seconds": pred.seconds}
        self._cache[key] = entry
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return entry

    def evaluate(self, dataset: str = "sst2", n: int = 200, seed: int = 42,
                 threshold: float = 0.5, max_length: int = 128, noise: float = 0.0,
                 quantized: bool = False, batch_size: int = 16, details: bool = True) -> dict:
        """Vienas testavimo paleidimas su nurodytais parametrais."""
        run = self._infer(dataset, n, seed, max_length, noise, quantized, batch_size)
        labels, proba = run["labels"], run["proba"]
        result = compute_metrics(labels, proba, threshold)
        count = len(labels)
        result["n"] = count
        result["latency_ms"] = 1000 * run["seconds"] / max(count, 1)   # vidutiniškai vienam tekstui
        result["throughput"] = count / run["seconds"] if run["seconds"] > 0 else None
        if details:
            if result["roc_auc"] is not None:
                fpr, tpr, _ = roc_curve(labels, proba)
                step = max(1, len(fpr) // 120)                     # praretiname taškus grafikui
                keep = sorted(set(range(0, len(fpr), step)) | {len(fpr) - 1})
                result["roc"] = [[float(fpr[i]), float(tpr[i])] for i in keep]
            # Didžiausios klaidos: modelis buvo užtikrintas, bet suklydo
            errors = [(abs(p - threshold), t, l, float(p))
                      for t, l, p in zip(run["texts"], labels, proba) if int(p >= threshold) != l]
            errors.sort(reverse=True)
            result["errors"] = [{"text": t[:300], "label": l, "proba": p} for _, t, l, p in errors[:8]]
        return result

    def sweep(self, param: str, values: list[float], base: dict) -> list[dict]:
        """Veiksnių analizė: keičia vieną parametrą, kiti lieka pastovūs."""
        rows = []
        for v in values:
            params = dict(base)
            params[param] = int(v) if param in ("max_length", "n") else float(v)
            r = self.evaluate(**params, details=False)
            rows.append({"value": v, **{k: r[k] for k in
                         ("accuracy", "precision", "recall", "f1", "roc_auc", "latency_ms")}})
        return rows
