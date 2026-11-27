# Start from official Python 3.12 slim image
FROM python:3.12-slim

# Prevent Python from writing bytecode and enable immediate log streaming
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install curl for container healthchecking
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency definition first to leverage Docker layer caching
COPY requirements.txt .

# Install CPU-only PyTorch first so sentence-transformers won't pull the CUDA build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install dependencies without caching pip wheels inside the layer
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code and create non-root runtime user
COPY . .
RUN mkdir -p /app/data /app/data_storage /app/chroma_db \
    && useradd --uid 1000 --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

# Expose FastAPI application port
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:${PORT:-8000}/health || exit 1

# Fix mounted volume ownership on upgrade, then drop privileges to appuser (uid 1000)
CMD chown -R appuser:appuser /app/data_storage /app/chroma_db && export HOME=/home/appuser && exec setpriv --reuid=1000 --regid=1000 --clear-groups uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --limit-concurrency 32 --timeout-keep-alive 30
