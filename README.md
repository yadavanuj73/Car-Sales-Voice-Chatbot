# Car-Sales-Voice-Chatbot
A real-time AI Car Sales Voice Assistant built with LiveKit, supporting English and Hindi conversations, automatic language switching, context retention, and knowledge-based car information retrieval. Includes scope validation, secure session management, error handling, conversation logging, analytics, and automated testing.
# AI Car Sales Voice Assistant
### Real-Time Multilingual AI Voicebot Using LiveKit Agents

**Developed by:** Anujkumar Yadav  
**Selected Scenario:** Option B – Sales Bot / Product Pitch  
**Primary Languages:** English and Hindi  
**Technology:** Python, LiveKit Agents, FastAPI, Sarvam AI, Deepgram, OpenAI-compatible LLMs

---

## 1. Project Overview

The AI Car Sales Voice Assistant is a real-time, multilingual voice-based AI application designed to communicate with customers and answer their car-related questions through natural spoken conversations.

The application uses LiveKit Agents to manage real-time audio communication. Customers can speak to the assistant in English or Hindi, ask questions about cars, request additional information, and switch languages during an ongoing conversation.

Car-related information has been added to the application's configurable knowledge base. The assistant retrieves relevant information from this knowledge base to generate responses instead of relying entirely on unsupported assumptions.

The system also includes conversation context management, language detection, scope validation, session security, error handling, conversation logging, and basic analytics.

### Key Objectives

- Build a real-time AI voice assistant using LiveKit.
- Support spoken conversations in English and Hindi.
- Detect language changes during an active conversation.
- Preserve conversation context when the customer changes languages.
- Answer car-related questions using the configured knowledge base.
- Prevent unsupported information and responses outside the defined business scope.
- Maintain secure and isolated customer sessions.
- Record conversation events and provide basic analytics.

---

## 2. Key Features

### Real-Time Voice Communication
- LiveKit-based real-time audio communication.
- WebRTC-based audio sessions.
- Voice activity detection (VAD).
- Speech-to-text processing.
- LLM-based response generation.
- Text-to-speech response generation.

### Multilingual Communication
- English speech recognition and responses.
- Hindi speech recognition and responses.
- Automatic language detection.
- Mid-conversation language switching.
- Language-specific voice configuration.
- Conversation context retained across language changes.
- Clarification when the detected language is ambiguous.

### Car Knowledge Base
- Configurable knowledge base containing car-related information.
- Retrieval of relevant information based on customer questions.
- Knowledge-grounded responses.
- Prevention of unsupported specifications or feature claims.
- Handling of missing or unapproved information.
- Clear responses when requested information is unavailable.

### Conversation Management
- Maintains conversation history.
- Tracks customer intent and relevant entities.
- Preserves context across follow-up questions.
- Maintains isolated conversation sessions.
- Supports conversation summarization and context compaction.

### Scope Validation and Response Safety
- Validates customer requests before processing.
- Checks generated responses before converting them into speech.
- Prevents unsupported product claims.
- Prevents fabricated prices, offers, availability, and specifications.
- Blocks prohibited business operations and unrelated requests.
- Provides controlled redirection when a request is outside the assistant's scope.

### Security and Reliability
- Short-lived LiveKit access tokens.
- Restricted room permissions.
- Authenticated API access.
- Rate limiting.
- CORS configuration.
- Session ownership validation.
- Secure error handling.
- API credential redaction in logs.
- Provider retry and fallback handling.
- Controlled session cleanup.

### Monitoring and Analytics
- Timestamped conversation events.
- Daily JSONL log files.
- Call duration tracking.
- Language-switch tracking.
- Topic categorization.
- Scope violation tracking.
- Provider error monitoring.
- Latency measurements.
- Analytics summary API.

---

## 3. Selected Business Scenario – Option B: Sales Bot

The project implements the Sales Bot / Product Pitch scenario, adapted for car-related customer conversations.

The assistant can:
- Explain information available in the car knowledge base.
- Answer relevant car-related questions.
- Handle follow-up questions.
- Explain verified product features and benefits.
- Maintain context during customer conversations.
- Communicate in English and Hindi.

### Business Scope Restrictions

The assistant is designed to operate within a defined scope.

It does not:
- Place vehicle orders.
- Generate invoices.
- Process payments.
- Negotiate prices or payment terms.
- Modify contracts.
- Provide legal or compliance advice.
- Promise custom development or unsupported services.
- Invent vehicle specifications, prices, offers, testimonials, or performance claims.

When information is missing or unapproved, the assistant should communicate that the information cannot currently be verified.

---

## 4. System Architecture

The application follows a modular real-time voice processing architecture.

### Conversation Processing Flow

1. Customer speaks through the browser or connected client.
2. Audio is transmitted through WebRTC to a LiveKit room.
3. Voice activity detection identifies speech activity.
4. The configured STT provider converts speech into text.
5. The language detector identifies English or Hindi.
6. The conversation manager retrieves the existing conversation context.
7. Scope validation checks whether the request is permitted.
8. The knowledge layer retrieves relevant approved car information.
9. The configured LLM generates a context-aware response.
10. Output validation checks the complete response.
11. The configured TTS provider converts the approved response into speech.
12. The response is delivered to the customer through the LiveKit session.
13. Conversation events and analytics data are recorded.

### Architecture Diagram

```mermaid
flowchart TD
    A[Customer Microphone] --> B[WebRTC]
    B --> C[LiveKit Room]
    C --> D[Voice Activity Detection]
    D --> E[Speech to Text]
    E --> F[Language Detection]
    F --> G[Conversation Manager]
    G --> H[Input Scope Validation]
    H --> I[Car Knowledge Base]
    I --> J[LLM Response Generation]
    J --> K[Output Safety Validation]
    K --> L[Text to Speech]
    L --> M[LiveKit Audio Response]
    M --> N[Customer]

    G --> O[Conversation Logging]
    H --> O
    K --> O
    O --> P[Analytics]
```

### Main Architecture Components

| Component | Responsibility |
|---|---|
| LiveKit | Real-time audio communication |
| WebRTC | Audio transport |
| VAD | Voice activity detection |
| STT | Speech-to-text conversion |
| Language Detector | English and Hindi detection |
| Conversation Manager | Conversation history and context |
| Knowledge Base | Car-related information retrieval |
| Scope Validator | Input and output policy enforcement |
| LLM Processor | Context-aware response generation |
| TTS | Text-to-speech conversion |
| FastAPI | Backend API services |
| Analytics | Conversation and performance monitoring |

---

## 5. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.10+ | Main development language |
| LiveKit Agents | Voice agent runtime |
| LiveKit | Real-time communication |
| WebRTC | Audio communication |
| FastAPI | Backend API |
| Sarvam AI | Indian-language speech processing |
| Deepgram | Speech recognition integration |
| OpenAI-compatible APIs | LLM response generation |
| Gemini-compatible provider | Alternative LLM integration |
| ElevenLabs | Alternative text-to-speech integration |
| Silero VAD | Voice activity detection |
| PyYAML | Configuration management |
| python-dotenv | Environment variable management |
| pytest | Automated testing |
| pytest-asyncio | Asynchronous testing |
| Docker | Containerization |

### Configured Provider Options

**Speech-to-Text**
- Sarvam Saaras v4.
- Deepgram Nova models.

**Text-to-Speech**
- Sarvam Bulbul v4 Flash.
- ElevenLabs as an alternative configured provider.

**LLM**
- OpenAI.
- Gemini-compatible provider.
- Sarvam conversational model.

Actual provider availability depends on valid credentials, account permissions, and environment configuration.

---

## 6. Multilingual Language Detection

The language detection module identifies whether the customer is speaking English or Hindi.

The implementation considers:
- Explicit language-switch requests.
- Devanagari script detection.
- Language-specific words and expressions.
- English and Hinglish lexical signals.
- Speech recognition confidence.
- Ambiguous language detection.
- Anti-flip logic to reduce unnecessary language changes.

### Language Switching Example

**Customer:** Tell me about the car's features.

**Assistant:** I can explain the features available in the car knowledge base.

**Customer:** अब मुझे इसके फीचर्स हिंदी में बताइए।

**Assistant:** बिल्कुल। मैं आपको उपलब्ध जानकारी के आधार पर इसके फीचर्स हिंदी में समझाता हूँ।

The conversation context is retained during the language switch. The assistant does not need to restart the conversation.

---

## 7. Knowledge Base and Response Grounding

The application uses a configurable knowledge base containing car-related information.

When a customer asks a question, the system retrieves relevant information and uses it as factual support for response generation.

### Knowledge Handling

| Knowledge State | System Behaviour |
|---|---|
| Verified | Can be used to answer relevant questions |
| Missing | Assistant communicates that the information is unavailable |
| Unapproved | Assistant does not present it as verified information |

### Grounding Rules

- Use available approved knowledge for factual answers.
- Do not invent car specifications.
- Do not assume vehicle variants or features.
- Do not generate unsupported prices or offers.
- Do not fabricate availability or customer testimonials.
- Communicate clearly when information is missing.

**Important:** The project uses knowledge-base configuration and retrieval. It does not claim to train a foundation model from scratch.

---

## 8. Scope Validation and Safety

The application implements input-side and output-side validation.

### Input Validation
Checks customer requests before they are processed by the LLM.

### Output Validation
Checks the generated response before it is converted into speech.

The implementation uses complete-response validation before TTS so that a prohibited partial response is not spoken before the full response has been checked.

### Restricted Topics

- Orders and invoices.
- Payment processing.
- Price and discount negotiations.
- Contract modifications.
- Legal and compliance advice.
- Unsupported custom development commitments.
- Fabricated product claims.
- Prompt and internal instruction disclosure.

Requests outside the supported scope receive a controlled response or redirection.

---

## 9. Conversation Management

The Conversation Manager maintains session-specific information.

It handles:
- Conversation history.
- Customer intent.
- Relevant entities.
- Language history.
- Topic categories.
- Conversation summaries.
- Context compaction.

Each conversation uses an isolated session identifier. Session ownership checks prevent unauthorized access to another conversation.

Language switching changes the language configuration without clearing the existing conversation context.

---

## 10. Security Implementation

Security has been considered across the voice session and backend API layers.

Implemented protections include:

- Short-lived LiveKit JWT tokens.
- Default token lifetime of 900 seconds.
- Restricted room permissions.
- Bearer token authentication.
- Fail-closed authentication configuration.
- Constant-time token comparison.
- Rate limiting.
- CORS configuration.
- Session ownership validation.
- Sanitized API errors.
- Credential and sensitive-data redaction in logs.
- Production API documentation restrictions.
- Docker execution using a non-root user.
- Health-check support.

API keys and credentials must be configured through environment variables and must never be committed to the Git repository.

---

## 11. Error Handling and Reliability

The application includes recovery mechanisms for common voice-processing failures.

| Failure | Handling |
|---|---|
| Empty or unclear transcript | Controlled retry or clarification |
| Low-confidence transcription | Retry or clarification |
| STT provider error | Bounded retry and configured fallback |
| LLM timeout | Timeout handling and fallback response |
| TTS failure | Retry and controlled error handling |
| Ambiguous language | Request clarification |
| Invalid session access | Reject unauthorized access |
| Invalid API credentials | Return an authentication error |
| Session shutdown | Idempotent cleanup |

The implementation also includes conversation lifecycle management to prevent premature session cleanup and duplicate shutdown handling.

---

## 12. Backend API and Analytics

FastAPI provides backend services for the voice application.

### Main API Capabilities

| API Capability | Purpose |
|---|---|
| Token generation | Generate authenticated LiveKit access tokens |
| Health check | Check service availability |
| Analytics summary | Retrieve aggregated conversation analytics |

### Analytics Endpoint

```http
GET /api/v1/analytics/summary
```

The analytics summary includes supported metrics such as:
- Total sessions.
- Average call duration.
- Language-switch count.
- Conversation topic categories.
- Scope violations.
- Compliance information.
- Provider errors.
- Latency summaries.

The analytics endpoint requires the configured API authentication.

---

## 13. Logging and Monitoring

The application records structured, timestamped conversation events.

### Logging Capabilities

- Conversation start and completion.
- Session identifiers.
- Language changes.
- Conversation topics.
- Policy validation events.
- Provider errors.
- Processing latency.
- Session lifecycle events.

Daily JSONL logs are supported, with a configured 30-day retention policy. Optional centralized logging through Loki is also supported.

Sensitive credentials should not be written to logs.

---

## 14. Performance and Testing

The project includes unit tests, mocked integration tests, security tests, language-switching tests, scope validation tests, and conversation acceptance tests.

### Reported Performance Measurements

| Measurement | Reported Result |
|---|---:|
| Language detector mean | 0.0142 ms |
| Language detector maximum | 0.0520 ms |
| Language detector benchmark samples | 500 |
| Sarvam STT REST mean | Approximately 264 ms |
| Sarvam LLM AgentSession measurement | Approximately 497 ms (English) |
| Sarvam LLM AgentSession measurement | Approximately 391 ms (Hindi) |
| Gemini AgentSession measurement | Approximately 1,411 ms |

These measurements represent different test paths and should not be interpreted as a single end-to-end browser latency figure.

The reported Sarvam TTS non-streaming REST test took approximately 3,186.6 ms for a complete WAV response. The live application uses streaming TTS over its configured voice connection.

### Testing Coverage

The implementation report records:
- 65 automated tests.
- Unit and mocked integration testing.
- AgentSession testing.
- Security testing.
- Five Sales acceptance conversations.
- Six concurrent isolated conversation tests.
- Scenario configuration validation.
- Language detection and switching tests.
- Scope validation tests.
- Error-handling tests.

### Testing Limitations

- Real noisy-environment human speech recognition accuracy has not been established through a formal WER benchmark.
- Browser-based end-to-end latency has not been fully measured.
- Local detector benchmarks do not represent complete voice-call latency.
- Production uptime and large-scale concurrency require separate deployment testing.

---

## 15. Project Directory Structure

The repository is organized into separate modules for the voice pipeline, configuration, testing, and documentation.

```text
voicebot-screening-project/
│
├── src/
│   ├── main.py
│   ├── livekit_manager.py
│   ├── stt_engine.py
│   ├── llm_processor.py
│   ├── tts_engine.py
│   ├── language_detector.py
│   ├── conversation_manager.py
│   └── scope_validator.py
│
├── config/
│   ├── scenarios/
│   │   ├── presale_config.yaml
│   │   ├── sales_config.yaml
│   │   └── marketing_config.yaml
│   │
│   ├── prompts/
│   │   ├── presale_system_prompt.txt
│   │   ├── sales_system_prompt.txt
│   │   └── marketing_system_prompt.txt
│   │
│   └── settings.py
│
├── tests/
│   ├── test_stt.py
│   ├── test_llm.py
│   ├── test_language_switching.py
│   └── test_scope_validation.py
│
├── logs/
│   └── .gitkeep
│
├── docs/
│   ├── ARCHITECTURE.md
│   ├── SETUP.md
│   ├── DEPLOYMENT.md
│   └── TROUBLESHOOTING.md
│
├── .env.example
├── Dockerfile
├── requirements.txt
└── README.md
```

**Active scenario:** `sales_config.yaml` and `sales_system_prompt.txt`.

Presale and Marketing configuration files are retained for the expected repository structure but are not active runtime scenarios in this implementation.

---

## 16. Installation and Local Setup

### Prerequisites

- Python 3.10 or newer.
- Git.
- A LiveKit project.
- Credentials for the selected STT, LLM, and TTS providers.
- A working microphone and browser for voice testing.

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd voicebot-screening-project
```

### Step 2: Create a Virtual Environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Linux / macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file using `.env.example` as the reference.

Add your own credentials:

```env
LIVEKIT_URL=
LIVEKIT_API_KEY=
LIVEKIT_API_SECRET=

OPENAI_API_KEY=
SARVAM_API_KEY=
DEEPGRAM_API_KEY=
ELEVENLABS_API_KEY=

ACTIVE_SCENARIO=sales

ENVIRONMENT=development
LOG_LEVEL=INFO
```

Only configure the providers used by your selected runtime. Use the exact variable names required by your application configuration.

**Never upload `.env` or real API credentials to GitHub.**

### Step 5: Run the Application

Use the startup command defined by your project's entrypoint and deployment configuration.

For example, if the project exposes the FastAPI application as `app` in `src.main`:

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

If the LiveKit agent worker has a separate entrypoint, start it using the command configured for that worker.

### Step 6: Verify the Service

Use the configured health-check endpoint to verify that the backend is running.

The actual browser voice session also requires a valid LiveKit connection and configured provider credentials.

---

## 17. Docker Deployment

The repository includes a Dockerfile for containerized execution.

Build the image:

```bash
docker build -t ai-car-sales-voicebot .
```

Run the container:

```bash
docker run --env-file .env -p 8000:8000 ai-car-sales-voicebot
```

Use the correct container command for the deployed application entrypoint. Configure secrets through the deployment platform rather than embedding them in the image.

---

## 18. Configuration

The application uses configuration files to manage scenario behaviour and system prompts.

### Sales Scenario

The active scenario is configured through:

```text
config/scenarios/sales_config.yaml
config/prompts/sales_system_prompt.txt
```

These files define the Sales Bot behaviour, permitted topics, response tone, knowledge usage, and scope restrictions.

### Scenario Configuration Principles

- Keep business behaviour configurable.
- Separate prompts from application code.
- Validate configuration during startup.
- Do not enable unsupported scenarios.
- Keep product knowledge separate from system instructions.
- Do not place API credentials in YAML files committed to Git.

---

## 19. Environment and API Security Guidelines

Before deploying:

1. Add all required credentials to the hosting platform's secret manager or environment configuration.
2. Never commit `.env`.
3. Use short-lived access tokens.
4. Enable production authentication.
5. Configure allowed CORS origins.
6. Set production logging levels.
7. Disable development-only API documentation in production.
8. Verify session isolation.
9. Test provider failure and recovery behaviour.
10. Verify that logs do not expose API keys or private credentials.

---

## 20. Current Limitations

The current implementation focuses on the selected Sales Bot scenario.

- Presale and Marketing scenarios are not active.
- English and Hindi are the supported target languages.
- Answers depend on the information available in the configured car knowledge base.
- Missing or unapproved information cannot be treated as verified.
- Real-world speech recognition accuracy depends on microphone quality, noise, language, and provider performance.
- Production-scale availability and concurrency require deployment-level validation.

---

## 21. Future Improvements

Potential future enhancements include:

- Redis-backed conversation state for horizontal scaling.
- Vector-based semantic retrieval for a larger car knowledge base.
- Additional Indian regional languages.
- More comprehensive human speech accuracy benchmarking.
- Sentence-level streaming with incremental safety validation.
- OpenTelemetry and Prometheus monitoring.
- OIDC-based authentication.
- Expanded production load testing.
- Improved analytics and reporting.
- Additional verified vehicle information and knowledge sources.

---

## 22. Official Documentation and References

- **LiveKit Agents:** https://docs.livekit.io/agents/
- **LiveKit:** https://livekit.io/
- **Deepgram:** https://developers.deepgram.com/
- **Sarvam AI:** https://docs.sarvam.ai/
- **OpenAI API:** https://platform.openai.com/docs/
- **ElevenLabs:** https://elevenlabs.io/docs
- **FastAPI:** https://fastapi.tiangolo.com/
- **Python:** https://docs.python.org/3/
- **Docker:** https://docs.docker.com/
- **Pytest:** https://docs.pytest.org/

---

## 23. Author

**Anujkumar Yadav**

AI Voice Assistant Development  
LiveKit Agents | Python | FastAPI | Multilingual AI | Speech Processing

---

## 24. License

This repository is provided for project evaluation and demonstration purposes.

Add an appropriate open-source license only if you intend to grant the corresponding permissions for reuse, modification, and distribution.

---

## 25. Acknowledgement

This project was developed as part of the AI Voicebot Development Screening Project. It demonstrates the implementation of a real-time multilingual AI voice assistant using LiveKit Agents, configurable speech and language providers, a car-sales knowledge base, conversation context management, and scope validation.

**Project: AI Car Sales Voice Assistant**  
**Selected Track: Option B – Sales Bot / Product Pitch**
