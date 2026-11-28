"""DI modelio apvalkalas (II lab. darbas – modelis ir integracija).

Modelis: DistilBERT, priderintas SST-2 sentimento klasifikavimui
(Hugging Face: distilbert/distilbert-base-uncased-finetuned-sst-2-english).
Modelis veikia lokaliai konteinerio viduje ant CPU – jokio išorinio API.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np

MODEL_ID = os.getenv("MODEL_ID", "distilbert/distilbert-base-uncased-finetuned-sst-2-english")


@dataclass
class Prediction:
    """Vieno spėjimų paketo rezultatas."""

    proba: np.ndarray        # P(teigiamas) kiekvienam tekstui
    seconds: float           # visa išvedimo (inference) trukmė sekundėmis


class SentimentModel:
    """Užkrauna modelį vieną kartą ir grąžina teigiamos klasės tikimybes.

    Palaikomi du variantai:
      * FP32 – originalūs 32 bitų svoriai;
      * INT8 – dinaminis kvantavimas (Linear sluoksniai -> 8 bitų),
        mažesnis ir greitesnis, bet gali šiek tiek prarasti tikslumo.
    """

    def __init__(self, model_id: str = MODEL_ID):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.fp32 = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
        self._int8 = None  # sukuriamas tik tada, kai pirmą kartą paprašoma
        # Teigiamos klasės indeksas pagal modelio konfigūraciją (SST-2: 1 = POSITIVE)
        label2id = {k.upper(): v for k, v in self.fp32.config.label2id.items()}
        self.pos_idx = label2id.get("POSITIVE", 1)

    # ------------------------------------------------------------------ #
    def _quantized(self):
        """Tingiai (lazy) sukuria INT8 modelio kopiją."""
        if self._int8 is None:
            torch = self.torch
            # ARM procesoriuose (pvz. Apple Silicon) reikia qnnpack variklio
            if "qnnpack" in torch.backends.quantized.supported_engines and \
                    "fbgemm" not in torch.backends.quantized.supported_engines:
                torch.backends.quantized.engine = "qnnpack"
            self._int8 = torch.quantization.quantize_dynamic(
                self.fp32, {torch.nn.Linear}, dtype=torch.qint8
            )
        return self._int8

    def info(self) -> dict:
        """Trumpa informacija apie modelį (rodoma puslapyje)."""
        n_params = sum(p.numel() for p in self.fp32.parameters())
        return {
            "model_id": self.model_id,
            "type": "NLP – teksto klasifikavimas (Transformer, DistilBERT)",
            "parameters": n_params,
            "labels": ["NEGATIVE", "POSITIVE"],
            "device": "CPU",
        }

    def predict_proba(self, texts: list[str], max_length: int = 128,
                      batch_size: int = 16, quantized: bool = False) -> Prediction:
        """Grąžina P(teigiamas) kiekvienam tekstui ir išvedimo trukmę.

        max_length – kiek daugiausia žetonų (tokens) modelis mato; ilgesni tekstai nukerpami.
        batch_size – kiek tekstų apdorojama vienu metu (veikia tik greitį).
        """
        torch = self.torch
        model = self._quantized() if quantized else self.fp32
        out: list[np.ndarray] = []
        start = time.perf_counter()
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                enc = self.tokenizer(texts[i:i + batch_size], truncation=True,
                                     max_length=max_length, padding=True, return_tensors="pt")
                probs = torch.softmax(model(**enc).logits, dim=-1)[:, self.pos_idx]
                out.append(probs.numpy())
        seconds = time.perf_counter() - start
        return Prediction(np.concatenate(out) if out else np.array([]), seconds)
