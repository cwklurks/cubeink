FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN git init villa && cd villa && git remote add origin https://github.com/ScrollPrize/villa.git \
    && git sparse-checkout set vesuvius/src/vesuvius \
    && git fetch --depth 1 --filter=blob:none origin adbc99aab32a9b3c960b4da54c25d2ccc8247433 && git checkout FETCH_HEAD
COPY . .
ENV NUMBA_CACHE_DIR=/tmp/numba
ENTRYPOINT ["python", "read_scroll.py"]
