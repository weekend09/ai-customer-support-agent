# Viable India voice agent

A voice-enabled AI assistant for **Viable India (OPC) Private Limited — India's AI Driven Think-Tank**,
grounded strictly in the content of [viableindia.com](https://viableindia.com).

Visitors can tap the mic in the chat bar or type. Gemini transcribes speech, answers
from the verified website knowledge base, and speaks the reply back as audio.

## Features

- **Voice in and out:** native microphone recording in `st.chat_input(accept_audio=True)`,
  Gemini speech-to-text, and Gemini TTS (`gemini-3.8-flash-lite-tts`) played back with
  `st.audio`. Choose from six prebuilt voices; autoplay is optional.
- **Grounded in viableindia.com:** `viable_india_knowledge.py` holds the company profile,
  founder, vision/mission, philosophy, principles, 7-stage delivery cycle, 8 services,
  12 domains, 2 active projects, contact details, privacy and terms. The system prompt
  forbids invented pricing, timelines, clients, or claims.
- **Guided 7-step project enquiry:** Full Name → Organisation → Email ID → Phone Number →
  Domain → Problem Summary → Review & Submit, matching the site's contact form. Answers
  can be given by voice, edited step by step, and sent as a prefilled email to
  `info@viableindia.com` (never submitted silently).
- **Per-visitor memory:** Mem0 + Qdrant when a Qdrant destination is configured;
  built-in session history when none is configured (so the app works on Streamlit
  Community Cloud with only a Gemini API key).
- **Streamed replies, accessibility & errors:** token streaming via `st.write_stream`,
  descriptive `alt=` on audio players, descriptive labels, and a clear HTTP 429 message.
- **Viable India branding:** paper-toned theme with the site's green/orange palette and
  logo, configured in `.streamlit/config.toml` (no custom CSS).

## Files

| File | What it is |
| --- | --- |
| `streamlit_app.py` | Streamlit Community Cloud entry point; runs `customer_support_agent.py` |
| `customer_support_agent.py` | The Streamlit app (chat/voice UI, guided enquiry, sidebar, knowledge browser) |
| `agent.py` | `VoiceAgent`: Gemini STT, grounded streaming chat, Gemini TTS, memory |
| `viable_india_knowledge.py` | Verified website facts used in the system prompt and knowledge browser |
| `assets/viable-india-logo.png` | Viable India logo used in the header/sidebar |
| `requirements.txt` | Python dependencies |
| `.env.example` | Optional settings template |
| `.streamlit/config.toml` | Viable India brand theme and telemetry setting |
| `Dockerfile`, `docker-compose.yml`, `.dockerignore` | Self-hosted deployment (app + Qdrant) |
| `tests/test_agent.py`, `tests/test_app.py` | Offline unit and AppTest UI tests (fakes, no API key needed) |

## Setup locally

Prerequisites: Python 3.10+ and a Google Gemini API key from
[Google AI Studio](https://aistudio.google.com/apikey).

```bash
cd ai_customer_support_agent
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

On Windows you can also run `powershell -ExecutionPolicy Bypass -File run_local.ps1`.

Open http://localhost:8501, paste your Gemini API key in the sidebar, then either:

1. Tap the microphone in the chat bar (or type) and ask, for example,
   *"What services do you offer?"* or *"Tell me about the AI examination portal"*.
2. Switch on **Guided 7-step enquiry** to collect a project brief by voice and send it
   by email to the Viable India team.

## Configuration

Settings are read from the environment / local `.env` first, then from `st.secrets`.

| Variable | Meaning | Default |
| --- | --- | --- |
| `GEMINI_API_KEY` | Gemini key; visitors can also enter it in the sidebar | none |
| `TTS_MODEL` | Gemini text-to-speech model | `gemini-3.8-flash-lite-tts` |
| `QDRANT_URL`, `QDRANT_API_KEY` | Qdrant Cloud / remote Qdrant for persistent memory | none |
| `QDRANT_PATH` | Embedded local Qdrant folder | none |
| `QDRANT_HOST`, `QDRANT_PORT` | Qdrant server address | `localhost`, `6333` |
| `MEM0_TELEMETRY` | Set to `false` to switch off Mem0 analytics | library default |

If **all** `QDRANT_*` settings are unset, the agent uses per-session conversation history
instead of Mem0/Qdrant — no vector database required.

## Deploy

### Streamlit Community Cloud

This repository (`weekend09/ai-customer-support-agent`) is deployed at
`https://weekend09-ai-customer-support-agent.streamlit.app` with `streamlit_app.py`
as the entry point. Pushing to `main` redeploys automatically.

To deploy your own copy:

1. Push this folder to a GitHub repository.
2. In [share.streamlit.io](https://share.streamlit.io), choose **Create app → Deploy a
   public app from GitHub**, select the repo, branch `main`, main file `streamlit_app.py`.
3. In **Advanced settings → Secrets**, optionally add:

   ```toml
   GEMINI_API_KEY = "AIza..."
   QDRANT_URL = "https://<your-cluster>.<region>.aws.cloud.qdrant.io:6333"
   QDRANT_API_KEY = "<your qdrant api key>"
   MEM0_TELEMETRY = "false"
   ```

   With only `GEMINI_API_KEY` in Secrets, every visitor shares that key and gets
   session-scoped memory. Without it, each visitor pastes their own key in the sidebar.
   For persistent memory across sessions, add Qdrant Cloud secrets.

### Self-hosted with Docker Compose

```bash
# Windows PowerShell: $env:GEMINI_API_KEY="AIza..."
export GEMINI_API_KEY=AIza...
docker compose up --build
```

Open http://localhost:8501. Qdrant memory persists in the `qdrant_storage` volume;
stop with `docker compose down` (add `-v` to clear memory).

## Tests

```bash
python -m unittest discover -s tests -v
```

All tests run offline with a fake Gemini client, fake TTS interactions, and fake memory.

## Keeping the agent in sync with the website

When viableindia.com changes, update the matching constants in
`viable_india_knowledge.py` and redeploy. The system prompt, knowledge browser, and
enquiry domain list all come from that single module.
