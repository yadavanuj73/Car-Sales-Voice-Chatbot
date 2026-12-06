# Known Limitations & External Verification Boundaries

This document transparently records verified capabilities, credential/plan limitations discovered during testing, and architectural tradeoffs.

---

## 1. Live Provider Verification & Credential Findings

| Integration / Check | Current Status | Findings & Notes |
|---|---|---|
| **LiveKit Cloud (`LIVEKIT_URL` + Token Minting)** | **IMPLEMENTED AND VERIFIED** | Connected via `LiveKitAPI.room.list_rooms` and verified least-privilege JWTs with `TokenVerifier`. |
| **Sarvam AI (`saaras:v4` STT, `sarvam-105b-conversations` LLM, `bulbul:v4-flash` TTS)** | **IMPLEMENTED AND VERIFIED** | Configured as the active live stack in `.env`; verified Indian English (`simran_en_sales`) and Hindi (`simran_hi_sales`) audio roundtrips and `AgentSession` turns. |
| **Docker Build & Running Container (`/health`, `/ready`)** | **IMPLEMENTED AND VERIFIED** | Built `sales-voicebot:latest` (non-root `voicebot`), confirmed HTTP `200` on `/health` and `/ready`. |
| **Google Gemini (`gemini-3.5-flash-lite` via OpenAI-compat)** | **IMPLEMENTED AND VERIFIED** | Active LLM in `.env` (`LLM_PROVIDER=openai`, `OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`); verified live via `AgentSession` (`1411 ms` EN, `1417 ms` HI). Note: `gemini-2.5-flash` is deprecated for new keys; `gemini-3.5-flash-lite` is active. |
| **Deepgram `nova-2` STT (`DEEPGRAM_API_KEY`)** | **IMPLEMENTED AND VERIFIED** | Key with `usage:write` scope (`DEEPGRAM_MODEL=nova-2`) verified `200 OK` on English (`0.999` conf) and Hindi (`0.986` conf), wired as automatic failover behind Sarvam `saaras:v4`. (`nova-3` returned `401` on this project tier.) |
| **ElevenLabs TTS (`ELEVENLABS_API_KEY`)** | **IMPLEMENTED BUT NOT LIVE-VERIFIED** | Returned `402 payment_required` ("Free users cannot use library voices via the API"). Disabled in `.env`; Sarvam `bulbul:v4-flash` provides active Indian English & Hindi TTS. |
| **Live Browser WebRTC Microphone Call** | **IMPLEMENTED BUT NOT LIVE-VERIFIED** | Live APIs, `AgentSession`, and container startup are verified; an interactive human microphone call via LiveKit Meet/Playground has not yet been recorded. |

---

## 2. Technical & Architectural Limitations

1. **Configurable Car Dealership Knowledge Catalog**: `config/knowledge/product_knowledge.yaml` ships as a replaceable Car Sales Bot catalog covering verified Renault India specifications (Kwid, Triber, Kiger). Swap or point `PRODUCT_KNOWLEDGE_PATH` to any audited dealership catalog before production launch.
2. **Lexical + Fuzzy Phonetic Knowledge Retrieval**: `ProductKnowledgeBase` uses deterministic keyword/phrase scoring, stemming, STT phonetic normalizations (`kuid`/`quid`/`qwid` -> `kwid`, `work flow` -> `workflow`), `difflib` fuzzy matching, Devanagari/Hinglish synonyms, and follow-up pronoun context (~4 ms per query with zero external vector DB dependency). Very large catalogs may benefit from hybrid embedding retrieval.
3. **Rule-Based Scope Validator**: `ScopeValidator` enforces deterministic regex/keyword boundaries independently of the LLM prompt. Highly obfuscated slang or multi-lingual paraphrasing should be monitored via audit logs.
4. **Full-Turn LLM Buffering Before TTS**: `SalesVoiceAgent.llm_node()` buffers the LLM stream to validate complete output before TTS receives any text, guaranteeing zero partial policy leaks at a slight TTFT tradeoff for long answers.
5. **In-Process Session State & Rate Limiting**: Session contexts, room ownership maps, and API rate limits live in process memory; horizontal multi-replica API scaling would require external shared state (e.g., Redis).
6. **Optional Loki Logging**: `LokiHandler` forwarding is implemented behind `LOKI_URL` with verified local JSONL fallback, untested against a live Grafana Loki server.
