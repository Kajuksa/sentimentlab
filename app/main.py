"""FastAPI programa: sujungia modelį (II lab.) ir jo testavimą (III lab.).

Maršrutai:
  GET  /               – web puslapis
  GET  /api/info       – modelio ir duomenų rinkinių informacija
  POST /api/predict    – atsiliepimų sentimento analizė (prototipo funkcija)
  POST /api/evaluate   – testavimo paleidimas su pasirinktais parametrais
  POST /api/sweep      – veiksnių analizė (vienas parametras keičiamas intervale)
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .evaluation import DATASETS, Evaluator, available_datasets

STATIC = Path(__file__).parent / "static"


# ---------------------------- užklausų schemos ---------------------------- #
class PredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=200)
    threshold: float = Field(0.5, ge=0.01, le=0.99)
    max_length: int = Field(128, ge=8, le=512)
    quantized: bool = False


class EvalParams(BaseModel):
    dataset: str = "sst2"
    n: int = Field(200, ge=10, le=2000)             # testavimo imties dydis
    seed: int = Field(42, ge=0, le=10_000)          # imties atkartojamumui
    threshold: float = Field(0.5, ge=0.01, le=0.99)  # sprendimo slenkstis P(teigiamas)
    max_length: int = Field(128, ge=8, le=512)      # maks. žetonų skaičius
    noise: float = Field(0.0, ge=0.0, le=0.5)       # rašybos klaidų dalis
    quantized: bool = False                         # INT8 kvantavimas
    batch_size: int = Field(16, ge=1, le=64)


class SweepRequest(BaseModel):
    param: Literal["threshold", "max_length", "noise", "n"]
    values: list[float] = Field(..., min_length=2, max_length=12)
    base: EvalParams


# ------------------------------- programa -------------------------------- #
def create_app(model=None) -> FastAPI:
    """Sukuria programą. `model` galima paduoti testuose (netikrą modelį);
    įprastai užkraunamas tikras Hugging Face modelis."""
    if model is None:
        from .model import SentimentModel
        model = SentimentModel()
    evaluator = Evaluator(model)
    app = FastAPI(title="SentimentLab", description="DI modelio integracija ir testavimas")

    def check_dataset(name: str):
        if name not in DATASETS or name not in {d["id"] for d in available_datasets()}:
            raise HTTPException(404, f"Duomenų rinkinys „{name}“ nerastas")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/info")
    def info():
        return {"model": model.info(), "datasets": available_datasets()}

    @app.post("/api/predict")
    def predict(req: PredictRequest):
        texts = [t.strip() for t in req.texts if t.strip()]
        if not texts:
            raise HTTPException(422, "Nėra teksto")
        pred = model.predict_proba(texts, max_length=req.max_length, quantized=req.quantized)
        items = [{"text": t, "proba": float(p),
                  "label": "POSITIVE" if p >= req.threshold else "NEGATIVE"}
                 for t, p in zip(texts, pred.proba)]
        positive = sum(i["label"] == "POSITIVE" for i in items)
        return {"items": items, "positive_share": positive / len(items),
                "latency_ms": 1000 * pred.seconds / len(items)}

    @app.post("/api/evaluate")
    def evaluate(p: EvalParams):
        check_dataset(p.dataset)
        return {"params": p.model_dump(), **evaluator.evaluate(**p.model_dump())}

    @app.post("/api/sweep")
    def sweep(req: SweepRequest):
        check_dataset(req.base.dataset)
        return {"param": req.param, "rows": evaluator.sweep(req.param, req.values, req.base.model_dump())}

    return app


def app_factory() -> FastAPI:
    """Įėjimo taškas uvicorn serveriui: uvicorn app.main:app_factory --factory"""
    return create_app()
