FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/silvia \
    SILVIA_HOST=0.0.0.0 \
    SILVIA_PORT=1814

# libraries needed by OpenCV
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# PyTorch for CPU: a much smaller image. To use a GPU, build with
#   --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124
# and give the container access to the GPU.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url ${TORCH_INDEX}

COPY api_main.py ./
COPY src ./src
COPY inputs ./inputs
COPY replication ./replication

# The container may run with the uid of the host user (see docker-compose.yml), so that the
# files in ./data and ./models belong to that user: home and working folders are open to any uid.
RUN mkdir -p /home/silvia /app/data /app/models && chmod -R 777 /home/silvia /app/data /app/models

EXPOSE 1814

HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=5 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('SILVIA_PORT', '1814') + '/health', timeout=4)"

CMD ["python", "api_main.py"]
