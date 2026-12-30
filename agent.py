"""Core of the AI customer support agent.

Google Gemini (gemini-3.5-flash-lite) writes the replies and transcriptions;
Mem0 keeps a per-customer memory of past interactions and customer profiles,
stored in Qdrant with Gemini embeddings (768 dimensions).
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta
from pathlib import Path

# Load a local .env file next to agent.py before importing mem0, which reads
# MEM0_TELEMETRY at import time. Real environment variables still win.
try:
    from dotenv import load_dotenv
except ImportError:  # optional at runtime; env vars and st.secrets still work
    pass
else:
    load_dotenv(Path(__file__).with_name(".env"))

from google import genai
from google.genai import types
from mem0 import Memory

MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIMS = 768
COLLECTION_NAME = "customer_support_gemini"
APP_ID = "customer-support"

SYSTEM_PROMPT = (
    "You are a customer support AI agent for TechGadgets.com, an online electronics store. "
    "Use the relevant past information about the customer (orders, preferences, earlier "
    "conversations) when it is provided. If something you need is not in that information, "
    "ask the customer for it instead of guessing."
)

RATE_LIMIT_MESSAGE = (
    "Rate limit reached (HTTP 429) from Google Gemini. Please wait a minute and try "
    "again, or check your API quota and billing in Google AI Studio "
    "(https://aistudio.google.com/apikey)."
)


def is_rate_limit_error(exc: BaseException) -> bool:
    """Detect Google Gemini 429 / quota errors across SDK error shapes."""
    if getattr(exc, "code", None) == 429:
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 429:
        return True
    text = str(exc).lower()
    return "429" in text or "resource_exhausted" in text or "quota" in text


def _streamlit_secret(name: str) -> str:
    """One secret from Streamlit's secrets (st.secrets), or "" when unavailable."""
    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is not None and name in secrets:
            return str(secrets[name]).strip()
    except Exception:
        # No Streamlit runtime, or no secrets.toml / secrets configured.
        pass
    return ""


def setting(name: str, default: str = "") -> str:
    """A configuration value: environment variable first, then Streamlit secrets.

    On Streamlit Community Cloud there are no environment variables, so the app's
    secrets (GEMINI_API_KEY, QDRANT_URL, QDRANT_API_KEY, ...) come from st.secrets.
    """
    value = os.getenv(name)
    if value and value.strip():
        return value.strip()
    secret = _streamlit_secret(name)
    return secret if secret else default


def build_memory_config(api_key: str | None = None) -> dict:
    """Mem0 configuration: Qdrant vector store + Gemini LLM and Gemini embedder.

    The caller's Gemini API key is passed in the provider configs, never stored in
    os.environ, so each visitor's key stays scoped to their own request.
    """
    url = setting("QDRANT_URL")
    path = setting("QDRANT_PATH")

    if url:
        qdrant = {
            "url": url,
            "collection_name": COLLECTION_NAME,
            "embedding_model_dims": EMBEDDING_DIMS,
        }
        api_key_qdrant = setting("QDRANT_API_KEY")
        if api_key_qdrant:
            qdrant["api_key"] = api_key_qdrant
    elif path:
        qdrant = {
            "path": path,
            "collection_name": COLLECTION_NAME,
            "embedding_model_dims": EMBEDDING_DIMS,
        }
    else:
        qdrant = {
            "host": setting("QDRANT_HOST", "localhost") or "localhost",
            "port": int(setting("QDRANT_PORT", "6333")),
            "collection_name": COLLECTION_NAME,
            "embedding_model_dims": EMBEDDING_DIMS,
        }

    key = api_key or setting("GEMINI_API_KEY")
    embedder_config = {"model": EMBED_MODEL, "embedding_dims": EMBEDDING_DIMS}
    llm_config = {"model": MODEL}
    if key:
        embedder_config["api_key"] = key
        llm_config["api_key"] = key

    return {
        "vector_store": {"provider": "qdrant", "config": qdrant},
        "embedder": {"provider": "gemini", "config": embedder_config},
        "llm": {"provider": "gemini", "config": llm_config},
    }


def qdrant_target() -> str:
    """Human-readable description of where Qdrant is expected, for error messages."""
    url = setting("QDRANT_URL")
    path = setting("QDRANT_PATH")
    if url:
        return url
    if path:
        return f"local folder {path}"
    return f"{setting('QDRANT_HOST', 'localhost')}:{setting('QDRANT_PORT', '6333')}"


_MEMORY_LOCK = threading.Lock()
_LOCAL_MEMORY_CACHE: dict[str, Memory] = {}


def get_memory(config: dict) -> Memory:
    """Return a Mem0 instance, sharing embedded Qdrant connections per folder.

    Qdrant local storage allows only one client per storage folder; opening a
    second one raises "Storage folder ... is already accessed by another
    instance of Qdrant client". Reuse a single instance for the lifetime of the
    process so Streamlit reruns and multiple browser sessions never open the
    same folder twice. Server/Cloud Qdrant configs need no caching.
    """
    path = config["vector_store"]["config"].get("path")
    if not path:
        return Memory.from_config(config)
    key = os.path.abspath(str(path))
    with _MEMORY_LOCK:
        if key not in _LOCAL_MEMORY_CACHE:
            _LOCAL_MEMORY_CACHE[key] = Memory.from_config(config)
        return _LOCAL_MEMORY_CACHE[key]


def reset_memory_cache() -> None:
    """Clear cached embedded memory instances (used by tests)."""
    with _MEMORY_LOCK:
        _LOCAL_MEMORY_CACHE.clear()


def _memory_items(result) -> list:
    """Mem0 v2 returns {"results": [...]}; older versions return a plain list."""
    if isinstance(result, dict):
        result = result.get("results", [])
    return list(result or [])


def memory_text(item) -> str:
    """Text of one Mem0 memory item, across Mem0 versions."""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return item.get("memory") or item.get("text") or json.dumps(item)
    return str(item)


class CustomerSupportAIAgent:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or setting("GEMINI_API_KEY") or None
        self.app_id = APP_ID
        self.client = genai.Client(api_key=self.api_key) if self.api_key else genai.Client()
        self.memory = get_memory(build_memory_config(self.api_key))

    # ----- memory -----

    def _search(self, query: str, user_id: str | None, limit: int = 5) -> list[str]:
        try:
            raw = self.memory.search(query=query, filters={"user_id": user_id}, top_k=limit)
        except (TypeError, ValueError):
            # Mem0 < 2.0 takes user_id directly and returns a list.
            raw = self.memory.search(query=query, user_id=user_id, limit=limit)
        return [memory_text(item) for item in _memory_items(raw)]

    def get_memories(self, user_id: str | None = None) -> list:
        try:
            raw = self.memory.get_all(filters={"user_id": user_id}, top_k=100)
        except (TypeError, ValueError):
            raw = self.memory.get_all(user_id=user_id)
        return _memory_items(raw)

    # ----- chat -----

    def handle_query(self, query: str, user_id: str | None = None) -> str:
        past = self._search(query, user_id)
        if past:
            context = "Relevant past information:\n" + "".join(f"- {line}\n" for line in past)
        else:
            context = "Relevant past information:\n- none found for this customer yet\n"

        full_prompt = f"{context}\nCustomer: {query}\nSupport Agent:"

        response = self.client.models.generate_content(
            model=MODEL,
            contents=full_prompt,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
        )
        answer = response.text.strip()

        self.memory.add(
            query, user_id=user_id, metadata={"app_id": self.app_id, "role": "user"}
        )
        self.memory.add(
            answer, user_id=user_id, metadata={"app_id": self.app_id, "role": "assistant"}
        )
        return answer

    # ----- voice transcription -----

    def transcribe_audio(self, audio) -> str:
        """Transcribe a recorded WAV (UploadedFile or file-like) with Gemini."""
        data = audio.getvalue() if hasattr(audio, "getvalue") else audio.read()
        if hasattr(audio, "seek"):
            audio.seek(0)
        audio_part = types.Part.from_bytes(data=data, mime_type="audio/wav")
        response = self.client.models.generate_content(
            model=MODEL,
            contents=[
                "Transcribe this audio recording verbatim. Return only the spoken text.",
                audio_part,
            ],
        )
        return response.text.strip()

    # ----- demo data -----

    def generate_synthetic_data(self, user_id: str) -> dict:
        today = datetime.now()
        order_date = (today - timedelta(days=10)).strftime("%B %d, %Y")
        expected_delivery = (today + timedelta(days=2)).strftime("%B %d, %Y")

        prompt = f"""Generate a detailed customer profile and order history for a TechGadgets.com customer with ID {user_id}. Include:
1. Customer name and basic info
2. A recent order of a high-end electronic device (placed on {order_date}, to be delivered by {expected_delivery})
3. Order details (product, price, order number)
4. Customer's shipping address
5. 2-3 previous orders from the past year
6. 2-3 customer service interactions related to these orders
7. Any preferences or patterns in their shopping behavior

Format the output as a JSON object."""

        response = self.client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are a data generation AI that creates realistic customer "
                    "profiles and order histories. Always respond with valid JSON."
                ),
                response_mime_type="application/json",
            ),
        )
        customer_data = json.loads(response.text)

        for key, value in customer_data.items():
            if isinstance(value, list):
                for item in value:
                    self.memory.add(
                        json.dumps(item),
                        user_id=user_id,
                        metadata={"app_id": self.app_id, "role": "system"},
                    )
            else:
                self.memory.add(
                    f"{key}: {json.dumps(value)}",
                    user_id=user_id,
                    metadata={"app_id": self.app_id, "role": "system"},
                )

        return customer_data
