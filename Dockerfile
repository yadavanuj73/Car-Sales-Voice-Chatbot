# ==============================================================================
# LiveKit Multilingual AI Sales Voicebot (Option B) - Production Dockerfile
# ==============================================================================
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    ACTIVE_SCENARIO=sales \
    API_HOST=0.0.0.0 \
    API_PORT=8000

WORKDIR /app

# Install minimal runtime dependencies (ffmpeg/libsndfile/curl for audio codecs & healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Python dependencies first for layer caching
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy application source and configuration
COPY config/ ./config/
COPY src/ ./src/
COPY logs/ ./logs/

# Run as non-root user and ensure writable logs directory
RUN groupadd --system --gid 10001 voicebot \
    && useradd --system --uid 10001 --gid voicebot --create-home voicebot \
    && chown -R voicebot:voicebot /app

USER voicebot

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

# Combined mode runs FastAPI health/token/analytics API alongside LiveKit AgentServer worker.
# Override CMD with `["python", "-m", "src.main", "start"]` to run worker-only.
CMD ["python", "-m", "src.main", "serve"]
