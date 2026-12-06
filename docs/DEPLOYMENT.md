# Deployment Guide — LiveKit Multilingual Sales Voicebot (Option B)

This guide provides step-by-step instructions for containerized and cloud deployment.

---

## 1. Docker Deployment

### Step 1: Prepare Environment Secrets
Create a `.env` file on the target host (never bake `.env` into the image):
```bash
cp .env.example .env
# Populate LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET,
# DEEPGRAM_API_KEY (or SARVAM_API_KEY), OPENAI_API_KEY,
# ELEVENLABS_API_KEY (or SARVAM_API_KEY), and strong API_AUTH_TOKEN.
```

### Step 2: Build the Container Image
```bash
docker build -t sales-voicebot:latest .
```

The [Dockerfile](file:///f:/voice%20chatbot/Dockerfile) runs as non-root user `voicebot` (`UID 10001`), exposes only port `8000`, pins dependencies from `requirements.txt`, and includes a native `HEALTHCHECK`.

### Step 3: Run the Container
```bash
docker run -d \
  --name sales-voicebot \
  --env-file .env \
  -p 8000:8000 \
  -v $(pwd)/logs:/app/logs \
  --restart unless-stopped \
  sales-voicebot:latest
```

### Step 4: Verify Health & Readiness
```bash
curl -f http://127.0.0.1:8000/health
curl -f http://127.0.0.1:8000/ready
```

---

## 2. Production Configuration Guidelines

1. **Set `ENVIRONMENT=production`**:
   - Disables Swagger UI (`/docs`) on FastAPI.
   - Enforces `API_AUTH_TOKEN` readiness verification.
2. **Restrict CORS (`ALLOWED_ORIGINS`)**:
   - Set exact frontend origin(s), e.g., `ALLOWED_ORIGINS=https://voice.yourcompany.com`. Never use `*`.
3. **Secrets Management**:
   - In AWS ECS/EKS, GCP Cloud Run/GKE, or Kubernetes, inject `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, `OPENAI_API_KEY`, `DEEPGRAM_API_KEY`, `ELEVENLABS_API_KEY`, `SARVAM_API_KEY`, and `API_AUTH_TOKEN` from AWS Secrets Manager, GCP Secret Manager, or KMS-encrypted Kubernetes Secrets.
4. **Separate Worker Scaling (Optional)**:
   - Run the FastAPI token/analytics API horizontally (`uvicorn src.main:app`) behind HTTPS ingress, and run LiveKit Agent workers (`python -m src.main start`) as independent auto-scaling worker replicas.

---

## 3. Monitoring & Logging

- **Structured JSON Logs**: Emitted to `stdout` with automatic credential redaction (`SecretRedactingFilter`).
- **Local JSONL Audit Trail**: Written to `logs/conversations_YYYY-MM-DD.jsonl` with automatic retention cleanup (`ANALYTICS_RETENTION_DAYS=30`).
- **Optional Centralized Logging**: Set `LOKI_URL=http://loki:3100/loki/api/v1/push` to ship logs to Grafana Loki via `python-logging-loki`.
- **Analytics Endpoint**: Query `GET /api/v1/analytics/summary` (with Bearer `API_AUTH_TOKEN`) for call durations, language switch counts, topic breakdown, scope compliance rate, and stage latencies.

---

## 4. Production Verification Checklist

1. Confirm `GET /ready` returns `200 OK` with `"ready": true` and `"scenario": "sales"`.
2. Mint a short-lived participant token via `POST /api/v1/livekit/token` using Bearer authentication.
3. Join the LiveKit room from an authorized WebRTC client and verify:
   - Initial Indian English greeting plays cleanly.
   - English product feature query returns grounded facts under `< 2.5s` E2E latency.
   - Mid-call switch to Hindi switches TTS voice and retains prior topic context.
   - Pricing / order / invoice / prompt-injection queries trigger safe redirection without calling TTS on unsafe content.
4. Confirm `logs/conversations_*.jsonl` contains turn telemetry with zero exposed secrets.
