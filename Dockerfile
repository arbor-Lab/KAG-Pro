# KAG-Pro API image — application code only, no model weights.
# BGE / reranker / NLI weights are mounted at runtime (HF_HOME) so the image stays small.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    SENTENCE_TRANSFORMERS_HOME=/models \
    CHROMA_PERSIST_DIR=/app/data/chroma_db

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# Dependency layer first: source changes must not invalidate the pip install.
COPY requirements.lock pyproject.toml ./
# CPU-only torch first: the default PyPI wheel drags ~2GB of CUDA runtime blobs
RUN pip install --upgrade pip \
    && pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu" \
    && pip install -r requirements.lock "python-multipart>=0.0.9"

COPY src ./src
RUN pip install -e .

COPY frontend ./frontend

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "frontend.server:app", "--host", "0.0.0.0", "--port", "8000"]
