# System Architecture — LiveKit Multilingual Sales Voicebot (Option B)

## 1. High-Level Voice Pipeline

Every caller turn traverses a deterministic, asynchronous pipeline inside `SalesVoiceAgent` ([livekit_manager.py](file:///f:/voice%20chatbot/src/livekit_manager.py)) and `VoicePipelineOrchestrator`:

```mermaid
flowchart TD
    A["User Microphone"] --> B["LiveKit WebRTC Room"]
    B --> C["Silero VAD (Voice Activity Detection)"]
    C --> D["Streaming STT Engine (Deepgram Nova-3 / Sarvam Saaras v4)"]
    D --> E["Bilingual Language Detector (En / Hi / Hinglish)"]
    E --> F["Conversation Context Manager (Isolated UUID Session)"]
    F --> G["Independent Sales Bot Scope Validator (Pre-LLM Input Gate)"]
    G -->|Blocked / Prompt Injection| R["Approved Bilingual Redirection"]
    G -->|Allowed| H["Controlled Knowledge Retrieval (ProductKnowledgeBase)"]
    H -->|Missing / Unapproved| M["Honest Missing-Info Fallback"]
    H -->|Verified| I["Sales LLM Generation (OpenAI + Bounded Context)"]
    I --> J["Response Safety Validator (Pre-TTS Gate)"]
    J -->|Unsafe / Leak| R
    J -->|Safe| K["Indian Accent / Hindi TTS Engine (ElevenLabs / Sarvam)"]
    R --> K
    M --> K
    K --> L["LiveKit Outbound Audio Streaming"]
    L --> Z["Caller Hears AI Response"]
```

---

## 2. Core Components

### 2.1 LiveKit Integration (`src/livekit_manager.py`)
- Uses `livekit.agents.AgentServer` with `_prewarm_worker` preloading `silero.VAD.load()`.
- `@server.rtc_session` connects with `AutoSubscribe.AUDIO_ONLY`, waits for participant identity, and binds an isolated UUID `ConversationContext` to `session_owner` and `room_name`.
- `SalesVoiceAgent` overrides:
  - `on_enter()`: Single polite welcome greeting (no repetition on later language switches).
  - `stt_node()`: Streams incoming audio frames to STT, captures transcript language/confidence/latency, and logs STT provider failures.
  - `on_user_turn_completed()`: Handles empty/noise audio, low-confidence audio clarification, bilingual detection + live TTS voice update, independent input scope validation, and verified knowledge retrieval. Raises `StopResponse` whenever a turn must be answered directly via `session.say()` without invoking the LLM.
  - `llm_node()`: Buffers streamed LLM chunks, measures LLM latency, enforces `ScopeValidator.validate_response()` BEFORE yielding any text to `tts_node()`, and recovers gracefully on timeout/errors.
  - `tts_node()`: Normalizes spoken punctuation/markdown via `TTSEngine.prepare_text_for_speech()` and streams synthesized audio frames.
  - `on_exit()` / `close` handler: Releases session resources and persists final duration/metrics to `AnalyticsService`.

### 2.2 Speech-to-Text Pipeline (`src/stt_engine.py`)
- Primary provider: `deepgram.STT(model="nova-3", language="multi", language_hint=["en", "hi"], interim_results=True, endpointing_ms=300, utterance_end_ms=1000, vad_events=True)`.
- Secondary/alternative provider: `sarvam.STTRealtime(model="saaras:v4", language="auto", mode="transcribe", stream_type="fast")`.
- Automatic `stt.FallbackAdapter` wiring when both Deepgram and Sarvam API keys are configured.
- `normalize_speech_event()` detects silence, filler-only noise (`uhh... hmm...`), and low-confidence poor audio (`confidence < 0.45`).

### 2.3 Bilingual Language Detection (`src/language_detector.py`)
- Combines deterministic checks in `< 1 ms`:
  1. Explicit switch patterns (`"Hindi mein baat karein"`, `"English please"`, `"switch to Hindi"`).
  2. Ambiguity patterns (`"Hindi or English?"`, low-confidence short fillers) triggering polite clarification.
  3. Devanagari Unicode script ratio (`\u0900-\u097F`).
  4. Romanized Hindi (Hinglish) grammatical markers vs English function words.
  5. **Single-word anti-flip guard**: Prevents switching language due to isolated borrowed words (`"Namaste, tell me about..."` or `"Platform Google Calendar integration kaise karta hai?"`).
  6. STT language + confidence fusion and deterministic `langdetect` fallback (`DetectorFactory.seed = 0`).

### 2.4 Conversation Manager (`src/conversation_manager.py`)
- Thread-safe per-UUID storage implementing the exact specification `ConversationContext` schema (`conversation_id`, `current_language`, `language_history`, `user_intent`, `entities_extracted`, `conversation_history`, `scenario="sales"`, `conversation_start_time`, `turn_count`, `sentiment`).
- Enforces `requester_id` ownership verification in `get_session()`.
- Applies configurable `conversation_max_turns_in_context` window compaction with rolling `summary` updates so memory stays bounded on 30+ minute calls.

### 2.5 Controlled Product Knowledge (`src/services/knowledge_base.py`)
- Loads replaceable YAML defined by `PRODUCT_KNOWLEDGE_PATH` ([product_knowledge.yaml](file:///f:/voice%20chatbot/config/knowledge/product_knowledge.yaml)).
- Separates entries into `KnowledgeStatus.VERIFIED`, `KnowledgeStatus.MISSING`, and `KnowledgeStatus.UNAPPROVED`.
- Unapproved or missing product feature queries return deterministic honest fallbacks without allowing LLM hallucination.

### 2.6 Independent Scope Validator (`src/scope_validator.py`)
- Reads rules from `sales_config.yaml` and runs **outside** the LLM:
  - **Pre-LLM Input Gate**: Blocks prompt injections, scenario overrides, pricing, payment terms, order processing, invoice generation, contract negotiation, legal advice, compliance advice, custom dev commitments, and unverified roadmap requests.
  - **Pre-TTS Output Gate**: Inspects generated text for currency/pricing leaks, invoice/order claims, legal/contract commitments, custom engineering promises, system prompt leakage, or unapproved claims before a single token reaches TTS.

### 2.7 Text-to-Speech Pipeline (`src/tts_engine.py`)
- **ElevenLabs** (`eleven_flash_v2_5` with `VoiceSettings`):
  - English (`en-IN`): Voice ID `pzxut4zZz4GImZNlqQ3H` (Raju), `speed=0.98`, `stability=0.55`, `similarity_boost=0.80`, `style=0.15`, `use_speaker_boost=True`.
  - Hindi (`hi-IN`): Voice ID `90ipbRoKi4CpHXvKVtl0` (Anika), `speed=0.96`, `stability=0.58`, `similarity_boost=0.82`, `style=0.10`.
- **Sarvam AI** (`bulbul:v4-flash`):
  - English (`en-IN`): `simran_en_sales`, `pace=1.0`.
  - Hindi (`hi-IN`): `simran_hi_sales`, `pace=1.0`.
- Live mid-call updates execute via `tts_plugin.update_options(...)` without dropping or restarting the LiveKit session.

---

## 3. Security Architecture

```mermaid
flowchart LR
    Client["Client App"] -->|"HTTPS + Bearer API_AUTH_TOKEN"| API["FastAPI Control API"]
    API -->|"Rate Limit + Input Regex"| TokenSvc["LiveKitTokenService"]
    TokenSvc -->|"Short-Lived Room-Scoped JWT (No Admin Grants)"| Client
    Client -->|"WebRTC Media Only"| LK["LiveKit Server"]
    LK --> Agent["SalesVoiceAgent Worker"]
    Agent -->|"SecretRedactingFilter"| Logs["JSONL Audit Logs / Optional Loki"]
```

- **Scenario Lock**: `Settings.enforce_sales_scenario_only` rejects any `ACTIVE_SCENARIO != "sales"`.
- **Least-Privilege LiveKit Tokens**: `can_publish=True`, `can_subscribe=True`, `room_join=True`, `room_admin=False`, `room_create=False`, `can_publish_data=False`, TTL capped `<= 3600s`.
- **Fail-Closed Auth**: Protected endpoints return HTTP `503` if `API_AUTH_TOKEN` is unset/placeholder and `401` on invalid Bearer tokens.
- **Secret Redaction**: `SecretRedactingFilter` and `redact_secrets()` scrub configured API keys, `sk-*`/`dg_*`/`xi_*` prefixes, and Bearer headers before console logging or JSONL file persistence.
