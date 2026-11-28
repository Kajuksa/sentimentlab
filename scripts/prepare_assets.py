"""Paruošia viską, ko reikia konteineriui (vykdoma Docker atvaizdo kūrimo metu):
  1) atsisiunčia modelį iš Hugging Face į vietinį kešą;
  2) atsisiunčia testavimo duomenis ir išsaugo kaip CSV į data/.

Po šio žingsnio konteineris veikia be interneto.
Paleidimas rankiniu būdu: python scripts/prepare_assets.py
"""
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
DATA = Path(__file__).resolve().parent.parent / "data"


def save(name: str, rows: list[tuple[str, int]]) -> None:
    with open(DATA / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows(rows)
    print(f"  {name}: {len(rows)} įrašų")


def main() -> None:
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from app.model import MODEL_ID

    print("Modelis:", MODEL_ID)
    AutoTokenizer.from_pretrained(MODEL_ID)
    AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

    print("Duomenys:")
    # SST-2 validation: 872 sakiniai; modelis mokytas tik su train dalimi
    sst = load_dataset("stanfordnlp/sst2", split="validation")
    save("sst2_validation.csv", [(r["sentence"].strip(), r["label"]) for r in sst])

    # IMDb test: 25 000 recenzijų – imame subalansuotą 600 įrašų imtį
    imdb = load_dataset("stanfordnlp/imdb", split="test")
    rng = random.Random(0)
    rows = []
    for label in (0, 1):
        idx = [i for i, l in enumerate(imdb["label"]) if l == label]
        rows += [(imdb[i]["text"].replace("<br />", " "), label) for i in rng.sample(idx, 300)]
    rng.shuffle(rows)
    save("imdb_test_sample.csv", rows)


if __name__ == "__main__":
    main()
