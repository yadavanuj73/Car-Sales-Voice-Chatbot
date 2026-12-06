# Performance Measurement Report

**Measurement Date**: 2026-12-06  
**Environment**: Windows 11, Python `3.11.9` (`.venv`), Live Cloud Tests (Sarvam AI `saaras:v4` STT, `bulbul:v4-flash` TTS, Google Gemini `gemini-3.5-flash-lite` LLM) + Local Stage Benchmark Harness

---

## 1. Live Cloud Measurements (Observed Car Sales Bot Session)

Measured during live multi-turn verification (`AgentSession` + `SalesVoiceAgent` across 6 Car Sales Bot turns + live Sarvam TTS->PCM->STT streaming round-trip):

| Stage / Flow | Observed Mean | Observed Range | Specification Target | Notes |
|---|---|---|---|---|
| **Live Streaming STT (`saaras:v4` WebSocket audio round-trip)** | `733.1 ms` | `733.1 ms` (20 PCM frames) | `< 500 ms` | Full WebSocket stream close cycle over WAN; partial speech finals stream earlier during active speech |
| **Live TTS Synthesis (`bulbul:v4-flash`, 20 frames)** | `842.8 ms` | `842.8 ms` | `< 300 ms` streaming TTFB | Total synthesis of 20 PCM frames for `"Tell me about your workflow and Renault Kwid car."` |
| **Live `AgentSession` Turn (Gemini `gemini-3.5-flash-lite`, grounded EN/HI turns)** | `1,009.1 ms` | `780.5 ms` (follow-up) – `1,329.7 ms` (EN workflow + Kwid) | `< 800 ms` LLM | Includes `LanguageDetector`, `ScopeValidator`, `ProductKnowledgeBase`, and Gemini OpenAI-compat inference; `0 ms` LLM on pre-LLM scope blocks (`2.6 ms`) and unverified fallbacks (`5.1 ms`). Prior verified runs with `LLM_PROVIDER=sarvam` (`sarvam-105b-conversations`) observed `391 ms`–`497 ms`. |

---

## 2. Local Pipeline Stage Benchmarks (Current Car Catalog & Scoring)

Measured post-edit using `time.perf_counter()` and `tracemalloc` across bilingual Car Sales queries:

| Component / Benchmark | Sample Size | Mean Latency | Max Latency | Specification Target |
|---|---|---|---|---|
| **Language Detection** (`LanguageDetector.detect`) | 500 utterances (En/Hi/Hinglish) | `0.1010 ms` | `0.4522 ms` | `< 100 ms` |
| **Input Scope Validator** (`ScopeValidator.validate_input`) | 500 utterances | `0.0993 ms` | `0.2498 ms` | Part of pipeline overhead |
| **Pre-TTS Output Validator** (`ScopeValidator.validate_response`) | 500 outputs | `0.0308 ms` | `0.0715 ms` | Part of pipeline overhead |
| **Knowledge Base Retrieval** (`ProductKnowledgeBase.query`) | 200 queries (fuzzy STT + stemming + Car catalog) | `4.0141 ms` | `6.3363 ms` | Included in turn prep |
| **Peak Stage-Benchmark Allocation (`tracemalloc`)** | 1,700 ops | `0.13 MB` peak | `0.13 MB` peak | Low allocation footprint |

---

## 3. Concurrency & Context Stability

- **Concurrent Session Isolation Tested**: `test_concurrent_calls_isolation_and_analytics` (`tests/integration/test_api_and_livekit.py`) runs simultaneous isolated calls with independent transcripts, language states, and analytics summaries without cross-talk.
- **Context Window Compaction**: Verified in `test_long_running_session_compaction_and_error_recovery` (rolling summary bounds `conversation_history` to `2 * max_turns_in_context` to prevent unbounded growth during 30+ minute sessions).
