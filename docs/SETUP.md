# Setup Guide — LiveKit Multilingual AI Sales Voicebot (Option B)

This guide explains how to set up and run the **LiveKit Multilingual AI Sales Voicebot** locally from a clean environment.

---

## 1. Prerequisites

- **Python**: `3.10+` (verified on Python `3.11.9`)
- **pip**: `24.0+`
- **Git**: For repository management
- **Docker** *(optional, for containerized deployment)*: Docker Engine / Docker Desktop
- **Provider Credentials** *(required only for live audio/cloud execution; automated unit, security, and mocked integration tests run offline)*:
  - LiveKit Cloud project or self-hosted LiveKit server (`LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`)
  - OpenAI API key (`OPENAI_API_KEY`)
  - Speech-to-Text credentials: Deepgram (`DEEPGRAM_API_KEY`) or Sarvam AI (`SARVAM_API_KEY`)
  - Text-to-Speech credentials: ElevenLabs (`ELEVENLABS_API_KEY`) or Sarvam AI (`SARVAM_API_KEY`)

---

## 2. Python Virtual Environment Setup

Create and activate an isolated virtual environment inside the project directory:

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

---

## 3. Dependency Installation

Install pinned dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

> **Note on Official LiveKit Package Naming**:
> The original screening document referenced `livekit-agents-deepgram`, `livekit-agents-elevenlabs`, and `livekit-agents-openai`. Those package names return HTTP 404 on PyPI; the official LiveKit Agents `1.9.1` plugin packages are `livekit-plugins-deepgram==1.9.1`, `livekit-plugins-elevenlabs==1.9.1`, `livekit-plugins-openai==1.9.1`, `livekit-plugins-silero==1.9.1`, and `livekit-plugins-sarvam==1.9.1`.

---

## 4. Environment Configuration

Copy `.env.example` to `.env` and populate your real credentials:

```bash
cp .env.example .env
```

Key environment variables:
- `ACTIVE_SCENARIO=sales` *(strictly locked to Option B: Sales Bot)*
- `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`
- `STT_PROVIDER=deepgram` *(or `sarvam`)* + `DEEPGRAM_API_KEY`
- `LLM_PROVIDER=openai` *(or `sarvam`)* + `OPENAI_API_KEY` + `OPENAI_MODEL=gpt-4o-mini`
- `TTS_PROVIDER=elevenlabs` *(or `sarvam`)* + `ELEVENLABS_API_KEY`
- `ELEVENLABS_VOICE_ID_EN=pzxut4zZz4GImZNlqQ3H` *(Raju — Indian English conversational)*
- `ELEVENLABS_VOICE_ID_HI=90ipbRoKi4CpHXvKVtl0` *(Anika — Indian Customer Care / Hindi)*
- `API_AUTH_TOKEN` *(strong random secret required for protected token/analytics/session endpoints)*
- `PRODUCT_KNOWLEDGE_PATH=config/knowledge/product_knowledge.yaml`

---

## 5. Product Knowledge Configuration

Replace or update [product_knowledge.yaml](file:///f:/voice%20chatbot/config/knowledge/product_knowledge.yaml) (or set `PRODUCT_KNOWLEDGE_PATH` in `.env`) with your organization's verified product features, specifications, workflows, integrations, case studies, success metrics, setup guides, and objection-handling entries. No pipeline code changes are required.

---

## 6. Running Locally

### Option A: Run the LiveKit Voice Agent Worker
```bash
# Development mode (auto-reload & LiveKit CLI logs)
python -m src.main dev

# Production worker mode
python -m src.main start
```

### Option B: Run the FastAPI Control & Token API Only
```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

### Option C: Run Both FastAPI API + LiveKit Agent Worker Together
```bash
python -m src.main serve
```

Verify health and readiness:
```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
```

---

## 7. Running Automated Tests

```bash
pytest tests/ -v
```
