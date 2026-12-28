FROM python:3.15.3-slim-trixie

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_SOURCE=package \
    MODEL_PACKAGE_DIR=/app/model_package \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serving.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-serving.txt \
    && python -m pip check

COPY src/api.py src/verify_package.py ./src/
COPY model_package/ ./model_package/

# Use only an export from your trusted registry. The pipeline contains a pickle.
USER 10001:10001
RUN python src/verify_package.py

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=45s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
