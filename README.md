# AI Customer Support Agent with Memory

A Streamlit chat app for a fictional electronics store, **TechGadgets.com**. The
assistant answers customer questions with Google Gemini (`gemini-3.5-flash-lite`),
transcribes voice messages with Gemini, and remembers each customer's past
interactions and profile in Mem0, stored in Qdrant with Gemini embeddings
(`models/gemini-embedding-001`, 768 dimensions).

## Features

- Chat interface for the support agent, one conversation per customer ID
- Persistent per-customer memory (Mem0 + Qdrant): every question and answer is saved,
  and the most relevant memories are added to the prompt
- Synthetic customer profiles and order histories generated with Gemini, for testing
  and demos
- Voice transcription: record a message in the sidebar, transcribe it with Gemini,
  review/edit it in the chat box, then send
- Gemini API key is passed per request to `google-genai` and Mem0 — visitor keys are
  never written to `os.environ`
- Clear rate-limit (HTTP 429) message when Gemini throttles requests
- Sidebar to pick a customer, generate demo data, view the profile and view stored memory

## Files

| File | What it is |
| --- | --- |
| `streamlit_app.py` | Entry point for Streamlit Community Cloud; runs `customer_support_agent.py` |
| `customer_support_agent.py` | The Streamlit app (UI, session state, sidebar, chat, error messages) |
| `agent.py` | `CustomerSupportAIAgent`: Gemini calls + Mem0 memory, and Qdrant settings |
| `requirements.txt` | Python dependencies |
| `.env.example` | Optional settings (Qdrant location, API key) |
| `.streamlit/config.toml` | App theme and telemetry setting |
| `.streamlit/secrets.toml.example` | Template for Streamlit Cloud / local secrets |
| `Dockerfile`, `docker-compose.yml`, `.dockerignore` | Self-hosted deployment (app + Qdrant) |
| `run_local.ps1` | Windows one-command local launcher |
| `tests/test_agent.py` | Offline tests of the agent (fake Gemini client and fake memory) |
| `tests/test_app.py` | Offline Streamlit UI test of the full flow, using AppTest |

## Prerequisites

- Python 3.10 or newer
- A Google Gemini API key (https://aistudio.google.com/apikey)
- Qdrant, one of:
  - **Docker (default)** — Qdrant on `localhost:6333`, the commands below
  - **No Docker** — set `QDRANT_PATH` to a folder and Qdrant runs embedded in the app
  - **Qdrant Cloud / remote server** — set `QDRANT_URL` and `QDRANT_API_KEY`

## Setup

```bash
cd ai_customer_support_agent
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Start Qdrant on localhost:6333 (skip this if you will use `QDRANT_PATH` or `QDRANT_URL`):

```bash
docker pull qdrant/qdrant
docker run -p 6333:6333 -p 6334:6334 \
    -v $(pwd)/qdrant_storage:/qdrant/storage:z \
    qdrant/qdrant
```

Optional settings — copy `.env.example` to `.env` and edit it (loaded automatically at
startup), export the variables in your shell, or on Streamlit Community Cloud put them in
the app's Secrets (see Deploy below). Each setting is read from the environment (including
`.env`) first, then from `st.secrets`:

| Variable | Meaning | Default |
| --- | --- | --- |
| `GEMINI_API_KEY` | Your Gemini key; can also be typed into the app sidebar | none |
| `QDRANT_HOST`, `QDRANT_PORT` | Qdrant server address | `localhost`, `6333` |
| `QDRANT_PATH` | Use an embedded local Qdrant in this folder instead of a server | none |
| `QDRANT_URL`, `QDRANT_API_KEY` | Remote Qdrant / Qdrant Cloud | none |
| `MEM0_TELEMETRY` | Set to `false` to switch off Mem0 usage analytics | library default |

## Run locally

No Docker needed: the local `.env` sets `QDRANT_PATH=./qdrant_data`, so Qdrant runs
embedded in the app and memory persists between restarts in that folder.

```bash
streamlit run streamlit_app.py        # or customer_support_agent.py
# Windows: powershell -ExecutionPolicy Bypass -File run_local.ps1
```

Open http://localhost:8501, then:

1. Paste your Gemini API key in the sidebar (or have `GEMINI_API_KEY` set).
2. Enter a customer ID, e.g. `CUST-1001`.
3. Click **Generate Synthetic Data** to create a profile and order history for that
   customer, then **View Customer Profile** or **View Memory Info** to inspect it.
4. Ask a question in the chat box, e.g. "Where is my order?" or "What did I buy last time?"
   — or record a **Voice message** in the sidebar; its transcription is placed in the chat
   box so you can review or edit it before sending.

## Deploy

### Option A — Streamlit Community Cloud

`streamlit_app.py` is the default entry point Streamlit Cloud looks for.

1. Push this folder to a GitHub repository (e.g. `weekend09/ai-customer-support-agent`).
2. In Qdrant Cloud (https://cloud.qdrant.io), create a free cluster and copy its endpoint
   URL and API key.
3. Go to https://share.streamlit.io → **Create app → Deploy a public app from GitHub**,
   choose your repository, branch `main`, main file path `streamlit_app.py`.
4. Open **Advanced settings → Secrets** and paste (see `.streamlit/secrets.toml.example`):

   ```toml
   GEMINI_API_KEY = "AIza..."
   QDRANT_URL = "https://<your-cluster>.<region>.aws.cloud.qdrant.io:6333"
   QDRANT_API_KEY = "<your qdrant api key>"
   MEM0_TELEMETRY = "false"
   ```

5. Click **Deploy**.

On Streamlit Cloud, the app reads these from `st.secrets` (see `setting()` in `agent.py`).
With Qdrant Cloud, memory survives restarts. Without a Qdrant Cloud account, set
`QDRANT_PATH = "/tmp/qdrant_data"` in Secrets for an embedded local Qdrant — memory then
resets whenever the app restarts.

### Option B — Self-hosted with Docker Compose

Runs the Streamlit app and Qdrant together, with Qdrant storage in a named volume:

```bash
export GEMINI_API_KEY=AIza...          # Windows PowerShell: $env:GEMINI_API_KEY="AIza..."
docker compose up --build
```

Open http://localhost:8501. The app talks to Qdrant at `qdrant:6333` and stores memory in
the `qdrant_storage` volume. Stop with `docker compose down` (add `-v` to delete memory).

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests run offline: the Gemini client and the Mem0 memory are replaced with fakes,
so no API key or Qdrant server is needed.

## How it works

- `handle_query` searches Mem0 for the customer's most relevant memories, puts them in
  the prompt, calls `gemini-3.5-flash-lite`, then saves both the question and the answer
  to memory.
- `generate_synthetic_data` asks `gemini-3.5-flash-lite` for a JSON customer profile with
  a recent high-end order, earlier orders, support interactions and shopping preferences,
  then stores each part in Mem0 for that customer.
- `transcribe_audio` sends a recorded WAV to `gemini-3.5-flash-lite` as an audio part; the
  transcript is pre-filled into the chat input for review before sending (each recording
  is transcribed once, tracked by its uploaded file ID).
- Mem0 uses provider `gemini` for both its LLM (`gemini-3.5-flash-lite`) and its embedder
  (`models/gemini-embedding-001`, 768 dimensions); Qdrant uses collection
  `customer_support_gemini` with `embedding_model_dims = 768`.
- Memory is scoped by `user_id` (the customer ID), so different customer IDs never see
  each other's history.
- HTTP 429 / quota errors from Gemini are caught by `report_error()` and shown with a
  dedicated rate-limit message.

## Notes

- Qdrant must be reachable before the app starts; if it is not, the app shows an error
  naming the address it tried.
- Embedded Qdrant (`QDRANT_PATH`) allows only one client per folder. `get_memory()` in
  `agent.py` shares a single connection across all Streamlit reruns and sessions in the
  same process, so the folder is never opened twice there. For multiple app processes or
  deployments, use a Qdrant server / Qdrant Cloud (`QDRANT_URL` + `QDRANT_API_KEY`).
  In embedded local mode, Mem0's internal embedding/LLM calls use the Gemini key supplied
  when the shared Qdrant client was first opened; use Qdrant server/Cloud if different
  visitors bring different Gemini keys to one hosted deployment.
- Mem0 2.x is expected (`mem0ai>=2.0`); the code also falls back to the older
  `user_id=` search/get_all signature of Mem0 1.x.
- The Gemini model name is set once in `agent.py` (`MODEL`).
