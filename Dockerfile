FROM python:3.11-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential gcc \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV VIRTUAL_ENV=/opt/venv
RUN python -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH" \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


FROM python:3.11-slim AS final

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgomp1 libstdc++6 \
  && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH="/opt/venv/bin:$PATH" \
    PIP_NO_CACHE_DIR=1

RUN addgroup --system app && adduser --system --group app
USER app

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=app:app deployment/ /app/deployment/
RUN [ -f /app/deployment/__init__.py ] || echo "" > /app/deployment/__init__.py

COPY --chown=app:app utils.py /app/utils.py
COPY --chown=app:app feature_engineering.py /app/feature_engineering.py

ENV MODEL_DIR="/app/deployment" \
    DECISION_THRESHOLD_MAIN="0.65" \
    DECISION_THRESHOLD_SIMPLE="0.14" \
    MAX_BATCH_SIZE="1000" \
    BUCKET_NAME="" \
    GCS_FEATURES_PATH="features.parquet"

EXPOSE 8080

CMD ["/bin/sh","-c","gunicorn deployment.app:app -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:${PORT:-8080} --workers 1 --timeout 300"]
