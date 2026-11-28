# SentimentLab

Vienas projektas dviem praktiniams darbams:

| Darbas | Kas jį dengia |
|---|---|
| **II – DI integracija sukurtoje sistemoje** | Klientų atsiliepimų analizės web prototipas, Hugging Face modelis, integracija **AI in Containers** (Docker) |
| **III – DI modelio testavimas** | Skiltys „Modelio testavimas“ ir „Veiksnių analizė“: 5 metrikos, lentelės, grafikai, keičiami parametrai, scikit-learn karkasas |

## Modelis

`distilbert/distilbert-base-uncased-finetuned-sst-2-english` – DistilBERT (Transformer, NLP teksto klasifikavimas),
~67 mln. parametrų, klasės POSITIVE / NEGATIVE. Veikia lokaliai konteineryje ant CPU, be išorinio API.

## Paleidimas

### GitHub Codespaces
1. Įkelkite šį katalogą į GitHub repozitoriją ir atidarykite **Code → Codespaces → Create codespace**
   (`.devcontainer` automatiškai įdiegia Docker).
2. Terminale: `docker compose up --build`
3. Pirmas kūrimas trunka kelias minutes (atsisiunčiamas PyTorch, modelis ~270 MB ir duomenys).
   Kai pasirodys `Uvicorn running on http://0.0.0.0:8000`, atidarykite prievadą 8000 (skiltis **Ports**).

### Lokaliai
```bash
docker compose up --build      # http://localhost:8000
docker compose run --rm sentimentlab pytest   # testai
```

## Struktūra

```
app/model.py        modelio užkrovimas, FP32 / INT8 kvantavimas, predict_proba()
app/evaluation.py   testavimo imtis, triukšmas, metrikos (sklearn.metrics), veiksnių analizė
app/main.py         FastAPI maršrutai
app/static/         web puslapis (HTML + JS, SVG grafikai, be išorinių bibliotekų)
data/               testavimo rinkiniai (hard_cases.csv – ranka rašytas; kiti atsisiunčiami kūrimo metu)
scripts/            prepare_assets.py – modelio ir duomenų atsisiuntimas į atvaizdą
tests/              pytest testai su netikru modeliu (nereikia PyTorch)
```

## Keičiami testavimo parametrai

| Parametras | Ką tikrina |
|---|---|
| Duomenų rinkinys (SST-2 / IMDb / sudėtingi atvejai) | srities poslinkį (domain shift) |
| Imties dydis, seed | rezultato stabilumą |
| Sprendimo slenkstis | Precision ir Recall kompromisą |
| max_length | kiek informacijos prarandama nukerpant ilgą tekstą; greitį |
| Rašybos klaidų triukšmas | atsparumą (robustness) |
| INT8 kvantavimas, batch | efektyvumą: vėlinimą prieš tikslumą |

## Metrikos

Accuracy, Precision, Recall, F1, ROC-AUC (+ klaidų matrica, vėlinimas). Pagrindimas ir šaltiniai – puslapio
skiltyje „Metrikos ir architektūra“.

## API

| Maršrutas | Paskirtis |
|---|---|
| `GET /api/info` | modelio ir rinkinių informacija |
| `POST /api/predict` | `{texts, threshold}` → sentimentas kiekvienam tekstui |
| `POST /api/evaluate` | testavimo paleidimas su parametrais |
| `POST /api/sweep` | vieno parametro keitimas reikšmių sekoje |

Interaktyvi dokumentacija: `/docs`.
