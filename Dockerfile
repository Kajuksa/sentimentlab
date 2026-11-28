# AI in Containers: modelis, API ir web puslapis viename atvaizde
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf-cache \
    TOKENIZERS_PARALLELISM=false

WORKDIR /srv

# 1) Priklausomybės (PyTorch – tik CPU variantas, kad atvaizdas būtų mažesnis)
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) Kodas
COPY app ./app
COPY data ./data
COPY scripts ./scripts
COPY tests ./tests

# 3) Modelis ir testavimo duomenys įkepami į atvaizdą -> veikia be interneto
RUN python scripts/prepare_assets.py
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

EXPOSE 8000
CMD ["uvicorn", "app.main:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
