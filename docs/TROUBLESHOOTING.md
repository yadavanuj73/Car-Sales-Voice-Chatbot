# Troubleshooting Guide — LiveKit Multilingual Sales Voicebot

---

## 1. Dependency & Installation Issues

- **Error: `livekit-agents-deepgram` / `livekit-agents-elevenlabs` / `livekit-agents-openai` not found on PyPI**
  - *Cause*: LiveKit Agents `1.x` uses the `livekit-plugins-*` package naming convention.
  - *Fix*: Install from [requirements.txt](file:///f:/voice%20chatbot/requirements.txt) or `pip install "livekit-agents[deepgram,elevenlabs,openai,silero,sarvam]==1.9.1"`.

- **Error: Dependency conflict with global `openai` or `pydantic` packages**
  - *Fix*: Always create and activate a dedicated project virtual environment (`.venv`) before running `pip install -r requirements.txt`.

---

## 2. LiveKit Connection & Token Failures

- **Agent worker fails to connect to `LIVEKIT_URL`**
  - *Check*: Verify `LIVEKIT_URL` starts with `wss://` (or `ws://` for local LiveKit dev server) and `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` match your LiveKit Cloud project.
- **`POST /api/v1/livekit/token` returns `503 Service Unavailable`**
  - *Cause*: `API_AUTH_TOKEN` or LiveKit credentials are still set to `.env.example` placeholders.
  - *Fix*: Populate real values in `.env` and restart the API process.
- **Participant cannot publish audio (`401` / room join rejected)**
  - *Check*: Verify the client joined the exact `room_name` minted in the JWT and within `LIVEKIT_TOKEN_TTL_SECONDS`.

---

## 3. Speech-to-Text (STT) Failures

- **`ValueError: language unknown is not supported` when using Sarvam `STTRealtime`**
  - *Cause*: `sarvam.STTRealtime` expects `"auto"` (not `"unknown"`) for automatic language identification.
  - *Fix*: Ensure `STTEngine` passes `language="auto"` (already configured in [stt_engine.py](file:///f:/voice%20chatbot/src/stt_engine.py)).
- **Frequent `"poor audio"` / low-confidence clarifications**
  - *Check*: Confirm microphone input is 16 kHz PCM without extreme clipping/background noise, or tune `min_confidence` in [sales_config.yaml](file:///f:/voice%20chatbot/config/scenarios/sales_config.yaml).
- **Deepgram WebSocket disconnects or timeouts**
  - *Fix*: Verify `DEEPGRAM_API_KEY` validity, network WebSocket egress to `api.deepgram.com`, or configure `SARVAM_API_KEY` so `stt.FallbackAdapter` activates automatically.

---

## 4. LLM Failures & Unexpected Fallbacks

- **Bot answers `"I don't have verified information about that particular feature at the moment."` for a valid product question**
  - *Cause*: The feature or synonym keywords are missing from `PRODUCT_KNOWLEDGE_PATH`.
  - *Fix*: Add the verified entry and relevant keywords to [product_knowledge.yaml](file:///f:/voice%20chatbot/config/knowledge/product_knowledge.yaml) with `status: "verified"`.
- **LLM returns `"temporary technical issue"`**
  - *Check*: Verify `OPENAI_API_KEY`, `OPENAI_MODEL`, and `LLM_TIMEOUT_SECONDS` (default `8.0s`).

---

## 5. TTS Failures & Voice Quality Issues

- **Voice sounds American instead of Indian English**
  - *Check*: Verify `ELEVENLABS_VOICE_ID_EN` is set to an Indian English voice (`pzxut4zZz4GImZNlqQ3H` or another Indian Voice Library ID) and `ELEVENLABS_MODEL=eleven_flash_v2_5`, or set `TTS_PROVIDER=sarvam` with `simran_en_sales`.
- **TTS does not switch to Hindi mid-call**
  - *Check*: Confirm caller spoke at least 2 Hindi/Hinglish markers (single-word anti-flip guard intentionally ignores isolated borrowed words) or used an explicit switch phrase like `"Hindi mein baat karein"`.

---

## 6. High Audio Latency

- **End-to-end latency exceeds 2.5 seconds**:
  1. Check `GET /api/v1/analytics/summary` to isolate which stage (`avg_stt_latency_ms`, `avg_llm_latency_ms`, `avg_tts_latency_ms`) is elevated.
  2. Ensure `ELEVENLABS_MODEL=eleven_flash_v2_5` (or `sarvam` `bulbul:v4-flash`) rather than heavier non-streaming models.
  3. Ensure `OPENAI_MODEL=gpt-4o-mini` and `LLM_MAX_TOKENS=220` to keep spoken responses concise.
  4. Deploy the LiveKit worker in the closest geographic region to your LiveKit media server (e.g., Mumbai / South Asia for Indian callers).

---

## 7. Configuration & Docker Issues

- **`ValidationError` on `ACTIVE_SCENARIO`**
  - *Cause*: Runtime is strictly locked to `sales` (Option B). Any attempt to set `ACTIVE_SCENARIO=presale` or `marketing` fails fast by design.
- **`docker build` fails with pipe error on Windows**
  - *Cause*: Docker Desktop daemon is not running (`//./pipe/dockerDesktopLinuxEngine` unavailable). Start Docker Desktop and re-run `docker build`.
