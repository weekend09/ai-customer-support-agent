"""Core of the AI customer support agent.

OpenAI (gpt-4o-mini) writes the replies; Mem0 keeps a per-customer memory of
past interactions and customer profiles, stored in Qdrant.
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

from mem0 import Memory
from openai import OpenAI

MODEL = "gpt-4o-mini"
TRANSCRIBE_MODEL = "gpt-4o-mini-transcribe"
APP_ID = "customer-support"
COLLECTION_NAME = "customer_support"

SYSTEM_PROMPT = (
    "You are a customer support AI agent for TechGadgets.com, an online electronics store. "
    "Use the relevant past information about the customer (orders, preferences, earlier "
    "conversations) when it is provided. If something you need is not in that information, "
    "ask the customer for it instead of guessing."
)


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
    secrets (OPENAI_API_KEY, QDRANT_URL, QDRANT_API_KEY, ...) come from st.secrets.
    """
    value = os.getenv(name)
    if value and value.strip():
        return value.strip()
    secret = _streamlit_secret(name)
    return secret if secret else default


def build_memory_config() -> dict:
    """Mem0 configuration. Where Qdrant lives comes from settings (env or st.secrets):

    - QDRANT_URL (+ optional QDRANT_API_KEY): a Qdrant server / Qdrant Cloud
    - QDRANT_PATH: embedded local Qdrant at that folder (no Docker needed)
    - otherwise QDRANT_HOST:QDRANT_PORT, default localhost:6333 (the Docker command in README)
    """
    url = setting("QDRANT_URL")
    path = setting("QDRANT_PATH")

    if url:
        qdrant = {"url": url, "collection_name": COLLECTION_NAME}
        api_key = setting("QDRANT_API_KEY")
        if api_key:
            qdrant["api_key"] = api_key
    elif path:
        qdrant = {"path": path, "collection_name": COLLECTION_NAME}
    else:
        qdrant = {
            "host": setting("QDRANT_HOST", "localhost") or "localhost",
            "port": int(setting("QDRANT_PORT", "6333")),
            "collection_name": COLLECTION_NAME,
        }

    return {
        "vector_store": {"provider": "qdrant", "config": qdrant},
        "llm": {"provider": "openai", "config": {"model": MODEL}},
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
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        self.app_id = APP_ID
        self.client = OpenAI(api_key=api_key) if api_key else OpenAI()
        self.memory = get_memory(build_memory_config())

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

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": full_prompt},
            ],
        )
        answer = response.choices[0].message.content

        self.memory.add(
            query, user_id=user_id, metadata={"app_id": self.app_id, "role": "user"}
        )
        self.memory.add(
            answer, user_id=user_id, metadata={"app_id": self.app_id, "role": "assistant"}
        )
        return answer

    # ----- voice transcription -----

    def transcribe_audio(self, audio) -> str:
        """Transcribe a recorded WAV (UploadedFile or file-like) to text."""
        transcript = self.client.audio.transcriptions.create(
            model=TRANSCRIBE_MODEL,
            file=audio,
        )
        return transcript.text.strip()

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

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a data generation AI that creates realistic customer profiles and order histories. Always respond with valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
        )
        customer_data = json.loads(response.choices[0].message.content)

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
