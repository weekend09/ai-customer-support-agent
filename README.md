# Viable India voice-only agent

A hands-free voice agent for **Viable India (OPC) Private Limited — India's AI Driven Think-Tank**,
grounded strictly in the content of [viableindia.com](https://viableindia.com).

**No button and no text are displayed anywhere in the app** — no title, no chat
transcript, no transcripts of your speech, no written replies, and no text input.
The microphone turns on automatically when the page loads: allow microphone
access, then just talk.

## How it works

1. On page load the app asks for microphone permission and starts listening
   automatically (no button to press).
2. Browser-side voice activity detection records each utterance as 16 kHz mono WAV.
3. Gemini transcribes the speech, answers from the verified website knowledge base,
   and Gemini TTS speaks the answer back automatically.
4. Keep talking: speaking while the agent replies interrupts it (barge-in), so the
   conversation flows hands-free.
5. The grounded system prompt still guides the seven-step project enquiry by voice
   (Full Name → Organisation → Email ID → Phone Number → Domain → Problem Summary →
   Review & Submit); no typed form or email link is shown on screen.

Errors (including Gemini HTTP 429) are logged to the server console and shown as a
brief red ring — never as text. Screen readers get spoken `aria-label` /
`aria-live` status text; no visual captions or transcript are provided, by design.

## Files

| File | What it is |
| --- | --- |
| `streamlit_app.py` | Streamlit Community Cloud entry point; runs `customer_support_agent.py` |
| `customer_support_agent.py` | Voice-only app: Gemini STT → grounded reply → Gemini TTS |
| `voice_stage.py` | CCv2 button-free stage: auto-start mic, VAD, WAV encoding, autoplay, barge-in |
| `agent.py` | `VoiceAgent`: Gemini STT, grounded chat, Gemini TTS, memory |
| `viable_india_knowledge.py` | Verified website facts used in the system prompt |
| `assets/viable-india-logo.png` | Viable India logo asset |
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
# Put GEMINI_API_KEY in .env (copy .env.example) or export it
streamlit run streamlit_app.py
```

On Windows you can also run `powershell -ExecutionPolicy Bypass -File run_local.ps1`.

Open http://localhost:8501, allow microphone access, and start speaking.
Microphone access requires `localhost` or HTTPS.

## Configuration

Settings are read from the environment / local `.env` first, then from `st.secrets`.
Because the UI has no text inputs, **`GEMINI_API_KEY` must be supplied via `.env`,
environment variable, or Streamlit Cloud secrets**.

| Variable | Meaning | Default |
| --- | --- | --- |
| `GEMINI_API_KEY` | Gemini key (required) | none |
| `TTS_MODEL` | Gemini text-to-speech model | `gemini-3.8-flash-lite-tts` |
| `QDRANT_URL`, `QDRANT_API_KEY` | Qdrant Cloud / remote Qdrant for persistent memory | none |
| `QDRANT_PATH` | Embedded local Qdrant folder | none |
| `QDRANT_HOST`, `QDRANT_PORT` | Qdrant server address | `localhost`, `6333` |
| `MEM0_TELEMETRY` | Set to `false` to switch off Mem0 analytics | library default |

If **all** `QDRANT_*` settings are unset, the agent uses per-session conversation
history — no vector database required.

## Deploy

### Streamlit Community Cloud

Push this folder to GitHub `main`; the app at
`https://weekend09-ai-customer-support-agent.streamlit.app` redeploys automatically
from `streamlit_app.py`.

In **share.streamlit.io → your app → Settings → Secrets**, add:

```toml
GEMINI_API_KEY = "AIza..."
QDRANT_URL = "https://<your-cluster>.<region>.aws.cloud.qdrant.io:6333"
QDRANT_API_KEY = "<your qdrant api key>"
MEM0_TELEMETRY = "false"
```

Only `GEMINI_API_KEY` is required; without `QDRANT_*`, memory is session-scoped.
To deploy a fresh copy, open
https://share.streamlit.io/deploy, choose the GitHub repo, branch `main`, and main
file `streamlit_app.py`, then add the secret above.

### Self-hosted with Docker Compose

```bash
# Windows PowerShell: $env:GEMINI_API_KEY="AIza..."
export GEMINI_API_KEY=AIza...
docker compose up --build
```

Open http://localhost:8501 (or put it behind HTTPS for remote microphone access).
Qdrant memory persists in the `qdrant_storage` volume; stop with `docker compose down`.

## Tests

```bash
python -m unittest discover -s tests -v
```

All tests run offline with a fake Gemini client and fake memory, and assert that no
text elements are rendered.

## Keeping the agent in sync with the website

When viableindia.com changes, update the matching constants in
`viable_india_knowledge.py` and redeploy. The system prompt comes from that module.
