FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision \
    && pip install "sentence-transformers==6.3.0" pillow fastapi "uvicorn[standard]"

WORKDIR /app
COPY embed_server.py /app/embed_server.py

EXPOSE 8000
CMD ["uvicorn", "embed_server:app", "--host", "0.0.0.0", "--port", "8000"]
