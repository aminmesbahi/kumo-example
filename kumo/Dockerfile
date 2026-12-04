FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
COPY wheels ./wheels
RUN pip install --no-cache-dir \
    --require-hashes \
    --only-binary=:all: \
    -r requirements.txt

RUN groupadd --system app \
    && useradd --system --gid app --home-dir /app app \
    && mkdir -p /data /app/scratch \
    && chown -R app:app /app /data

COPY --chown=app:app main.py classic_ml.py ./

USER app

CMD ["python", "main.py"]