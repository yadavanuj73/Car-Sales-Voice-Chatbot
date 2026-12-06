# Automated Test Execution Report

**Execution Date**: 2026-12-06  
**Environment**: Windows 11, Python `3.11.9` (`.venv`), `pytest==9.0.2`, `pytest-asyncio==1.3.0`, Docker Desktop `29.4.0`

---

## 1. Automated Pytest Suite (Post-Final-Edit)

- **Command**: `.\.venv\Scripts\python.exe -m pytest tests/ -v`
- **Total Tests Executed**: **65** (unit, security, mocked provider integration, FastAPI `TestClient`, cryptographic `TokenVerifier`, and LiveKit `AgentSession`)
- **Passed**: **65**
- **Failed**: **0**
- **Skipped**: **0**

---

## 2. Live Cloud & Container Verification Results (Observed)

In addition to the offline automated test suite, the following live integrations were verified directly against cloud APIs and Docker:

| Integration / Check | Observed Result | Measured Latency / Evidence | Status |
|---|---|---|---|
| **LiveKit Cloud API & Token Service** | `LiveKitAPI.room.list_rooms` succeeded; `POST /api/v1/livekit/token` issued least-privilege JWT verified by `TokenVerifier`. | HTTP 200 | **IMPLEMENTED AND VERIFIED** |
| **LiveKit `AgentSession` + `SalesVoiceAgent` (Car Sales Bot)** | Verified 6 live multi-turn interactions with `gemini-3.5-flash-lite`: Kwid + workflow (`"tell me abput ypur work flow/workflow and kuid/kwid car"`), follow-up `"its safety and ground clearance"`, Triber vs Kiger comparison, mid-call Hindi switch, pre-LLM on-road price/EMI block, and honest fallback (`"hovercar"`). | Gemini turns: `780.5 ms` – `1329.7 ms`; Price block: `2.6 ms`; Missing fallback: `5.1 ms` | **IMPLEMENTED AND VERIFIED** |
| **Sarvam AI Live Streaming Audio Round-Trip** (`bulbul:v4-flash` TTS -> `saaras:v4` WebSocket STT -> KB) | Synthesized 20 real PCM frames for `"Tell me about your workflow and Renault Kwid car."`, streamed audio through `saaras:v4` WebSocket STT (`'Tell me about your workflow and Renault Quid car.'`), and verified KB normalized `'quid' -> 'kwid'` to `verified` (`feat_kwid_overview`, `product_0`, `wf_showroom_test_drive`, `cs_urban_commuter_kwid`). | TTS `842.8 ms`; Streaming STT `733.1 ms` | **IMPLEMENTED AND VERIFIED** |
| **Deepgram STT** (`nova-2` with `usage:write` key) | Verified live transcription on English and Hindi as automatic failover behind Sarvam `saaras:v4`. (`nova-3` returned `401` on this project tier.) | HTTP 200 on `nova-2` | **IMPLEMENTED AND VERIFIED** |
| **Docker Build & Container Startup** (`sales-voicebot:latest`) | Built non-root `python:3.11-slim` image, booted `src.main serve`, verified `GET /health` (`200 OK`), `GET /ready` (`200 OK`), and confirmed `.env` is excluded from `/app`. | Verified post-final edit | **IMPLEMENTED AND VERIFIED** |
| **ElevenLabs TTS** (`ELEVENLABS_API_KEY`) | `/v1/text-to-speech` returned `402 payment_required` ("Free users cannot use library voices via the API"). Replaced in active config by Sarvam `bulbul:v4-flash`. | Blocked by free-tier plan restriction | **IMPLEMENTED BUT NOT LIVE-VERIFIED** |

---

## 3. Breakdown by Pytest Suite

| Test File | Category | Count | Result | Coverage Summary |
|---|---|---|---|---|
| `tests/test_stt.py` | Unit + Mocked Integration | 8 | 8 PASSED | En/Hi normalization, empty/silence/filler noise handling, low-confidence poor audio, bounded retries, persistent failure error propagation, timeouts, Deepgram & Sarvam plugin construction |
| `tests/test_llm.py` | Unit + Mocked Integration | 6 | 6 PASSED | Context-aware Car Sales grounding (`Kwid`, `Triber`, `Kiger`), verified KB usage, Devanagari Hindi KB lookup & STT typo resilience (`"work flow"`, `"kuid"`), Sarvam LLM plugin construction, missing/unapproved fallbacks, timeouts, invalid provider responses |
| `tests/test_language_switching.py` | Unit | 6 | 6 PASSED | En->Hi explicit & Hinglish switching, Devanagari & Hi->En switching, single-word anti-flip guard, ambiguous input clarification, multi-turn entity/context preservation, Indian English & Hindi TTS voice profile switching |
| `tests/test_scope_validation.py` | Unit + Security | 32 | 32 PASSED | Valid automotive education queries; blocks on pricing/on-road/discounts (En/Hi), EMI/down-payment, car booking/orders, invoices (En/Hi), warranty/contract negotiation, legal, compliance, custom dev, unannounced features; prompt injection & indirect bypass; pre-TTS output gate blocking leaks |
| `tests/integration/test_voice_pipeline.py` | Mocked Integration + LiveKit `AgentSession` | 5 | 5 PASSED | Schema validation across 3 scenario configs (runtime locked to `sales`); 5 end-to-end Car Sales Bot acceptance conversations; adversarial pre-TTS pipeline block; long-running window compaction & error recovery; genuine `AgentSession` + `SalesVoiceAgent` lifecycle |
| `tests/integration/test_api_and_livekit.py` | Local + Mocked Integration | 2 | 2 PASSED | FastAPI `/health`, `/ready`, `/api/v1/scenario`, `/api/v1/livekit/token`, `/api/v1/analytics/summary`, cryptographic `TokenVerifier` claims verification, 6 concurrent isolated calls + analytics |
| `tests/security/test_security.py` | Security | 6 | 6 PASSED | Scenario lock rejection (`presale`/`marketing`), cross-session ownership isolation (`HTTP 403`), room mismatch & path traversal rejection, fail-closed auth (`503`/`401`) & rate limiting (`429`), non-wildcard CORS, secret redaction in logs & JSONL |
