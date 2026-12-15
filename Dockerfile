# Training and evaluation with the same versions as the training machine. Example:
#   docker build -t brats-seg .
#   docker run --gpus all -v /path/to/brats2023:/data:ro -v /path/to/outputs:/outputs \
#     brats-seg train --arm baseline
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
COPY requirements-pod.txt .
RUN pip install --no-cache-dir numpy==2.3.5 -r requirements-pod.txt
COPY src src
COPY configs configs
ENV PYTHONPATH=src PYTHONUNBUFFERED=1 DATA_ROOT=/data OUT_ROOT=/outputs
ENTRYPOINT ["python", "-m", "brats_seg.cli"]
