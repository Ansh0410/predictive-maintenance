FROM python:3.15.3-slim-trixie
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/home/user \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* && useradd -m -u 1000 user
WORKDIR /home/user/app
COPY requirements-serving.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-serving.txt "huggingface_hub==1.3.7" \
    && python -m pip check
COPY src/api.py src/verify_package.py ./src/
COPY startup.py .
USER 1000
EXPOSE 7860
CMD ["python", "startup.py"]
