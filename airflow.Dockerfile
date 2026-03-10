FROM apache/airflow:2.8.1-python3.11

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc \
    && rm -rf /var/lib/apt/lists/*

USER airflow
RUN pip install --no-cache-dir \
    opensearch-py \
    arxiv \
    docling \
    psycopg2-binary \
    requests \
    PyMuPDF \
    easyocr \
    sentence-transformers==3.3.1

RUN pip install --no-cache-dir einops
