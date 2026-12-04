FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# ---- Optional CPU-only build (smaller image, CPU hosts only) ----------------
# The default `kumo-engine` install pulls the CUDA torch wheel on Linux x86-64
# (~5-6 GB image). If you only ever run on CPU, uncomment the next line to
# install a CPU-only torch first so the kumo-engine install keeps it:
#RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
# -----------------------------------------------------------------------------

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY main.py classic_ml.py .

CMD ["python", "main.py"]