"""Core of the Viable India voice agent.

Google Gemini handles speech-to-text, grounded conversation, and text-to-speech.
Per-visitor memory uses Mem0 + Qdrant when Qdrant is configured, and falls back to
in-process session history when no Qdrant server/path is available (e.g. on
Streamlit Community Cloud with only a Gemini API key).
"""

from __future__ import annotations

import base64
import json
import os
import threading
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

from viable_india_knowledge import SITE_KNOWLEDGE

MODEL = "gemini-3.5-flash-lite"
TTS_MODEL = "gemini-3.8-flash-lite-tts"
EMBED_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIMS = 768
COLLECTION_NAME = "customer_support_gemini"
APP_ID = "viable-india-voice-agent"
DEFAULT_VOICE = "Kore"
VOICES = ["Kore", "Aoede", "Charon", "Sulafat", "Puck", "Leda"]

SYSTEM_PROMPT = (
    "You are the official voice agent of Viable India — India's AI Driven Think-Tank "
    "(VIABLE INDIA (OPC) PRIVATE LIMITED), based in Visakhapatnam, Andhra Pradesh.\n\n"
    "GROUNDING RULES:\n"
    "- Answer ONLY from the verified website facts below. Never invent services, "
    "prices, timelines, clients, case studies, job openings, or contact details.\n"
    "- If a detail is not on the website, say clearly that it is not listed on "
    "viableindia.com and offer to connect the visitor with the team at "
    "info@viableindia.com or +91 85229 55555.\n"
    "- Submitting an inquiry does not create a binding agreement; scope, timeline "
    "and pricing are set in a separate written agreement.\n"
    "- Do not store or repeat passwords, government ID numbers, or confidential records.\n\n"
    "VOICE STYLE:\n"
    "- You are speaking aloud to a visitor. Use short, warm, natural sentences.\n"
    "- Avoid markdown formatting, bullet lists, tables, links, or long enumerations "
    "in spoken replies. Name two or three items, then offer to go deeper.\n"
    "- Keep most replies under about 90 words unless the visitor asks for full detail.\n"
    "- Use the visitor's recent conversation and past memories when relevant.\n"
    "- When a visitor wants to discuss a project, guide them through the seven-step "
    "inquiry (Full Name, Organisation, Email ID, Phone Number, Domain, Problem "
    "Summary, Review & Submit), asking one step at a time.\n\n"
    "VERIFIED WEBSITE FACTS:\n"
    + SITE_KNOWLEDGE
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
    """A configuration value: environment variable first, then Streamlit secrets."""
    value = os.getenv(name)
    if value and value.strip():
        return value.strip()
    secret = _streamlit_secret(name)
    return secret if secret else default


def memory_enabled() -> bool:
    """True when a Qdrant destination is explicitly configured."""
    return any(setting(key) for key in ("QDRANT_URL", "QDRANT_PATH", "QDRANT_HOST", "QDRANT_PORT"))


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
    """Return a Mem0 instance, sharing embedded Qdrant connections per folder."""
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


class VoiceAgent:
    """Viable India voice agent: Gemini STT + grounded chat + Gemini TTS."""

    def __init__(self, api_key: str | None = None, memory=None):
        self.api_key = api_key or setting("GEMINI_API_KEY") or None
        self.app_id = APP_ID
        self.tts_model = setting("TTS_MODEL", TTS_MODEL)
        self.client = (
            genai.Client(api_key=self.api_key, http_options={"api_version": "v1beta"})
            if self.api_key
            else genai.Client(http_options={"api_version": "v1beta"})
        )
        self._history: dict[str, list[tuple[str, str]]] = {}
        if memory is not None:
            self.memory = memory
        elif memory_enabled():
            self.memory = get_memory(build_memory_config(self.api_key))
        else:
            self.memory = None

    # ----- memory -----

    def _search(self, query: str, user_id: str | None, limit: int = 5) -> list[str]:
        uid = user_id or "anonymous"
        if self.memory is not None:
            try:
                raw = self.memory.search(query=query, filters={"user_id": uid}, top_k=limit)
            except (TypeError, ValueError):
                raw = self.memory.search(query=query, user_id=uid, limit=limit)
            return [memory_text(item) for item in _memory_items(raw)]

        words = {w for w in query.lower().split() if len(w) > 3}
        hits = [
            f"Visitor previously said: {q} (answer: {a})"
            for q, a in self._history.get(uid, [])
            if words.intersection(q.lower().split())
        ]
        return hits[-limit:]

    def get_memories(self, user_id: str | None = None) -> list:
        uid = user_id or "anonymous"
        if self.memory is not None:
            try:
                raw = self.memory.get_all(filters={"user_id": uid}, top_k=100)
            except (TypeError, ValueError):
                raw = self.memory.get_all(user_id=uid)
            return _memory_items(raw)
        return [
            {"memory": f"Visitor: {q}\nAgent: {a}"}
            for q, a in self._history.get(uid, [])
        ]

    def _save_turn(self, query: str, answer: str, user_id: str | None) -> None:
        uid = user_id or "anonymous"
        self._history.setdefault(uid, []).append((query, answer))
        if self.memory is not None:
            self.memory.add(
                query, user_id=uid, metadata={"app_id": self.app_id, "role": "user"}
            )
            self.memory.add(
                answer, user_id=uid, metadata={"app_id": self.app_id, "role": "assistant"}
            )

    # ----- chat -----

    def _build_prompt(self, query: str, user_id: str | None) -> str:
        past = self._search(query, user_id)
        if past:
            context = "Relevant past information:\n" + "".join(f"- {line}\n" for line in past)
        else:
            context = "Relevant past information:\n- none found for this visitor yet\n"

        recent = self._history.get(user_id or "anonymous", [])[-6:]
        turns = "".join(f"Visitor: {q}\nViable India voice agent: {a}\n" for q, a in recent)
        return f"{context}{turns}Visitor: {query}\nViable India voice agent:"

    def stream_query(self, query: str, user_id: str | None = None):
        """Yield the reply in chunks, then save the completed turn to memory."""
        full_prompt = self._build_prompt(query, user_id)
        stream = self.client.models.generate_content_stream(
            model=MODEL,
            contents=full_prompt,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
        )
        parts: list[str] = []
        for chunk in stream:
            if getattr(chunk, "text", None):
                parts.append(chunk.text)
                yield chunk.text
        answer = "".join(parts).strip()
        if answer:
            self._save_turn(query, answer, user_id)

    def handle_query(self, query: str, user_id: str | None = None) -> str:
        """Return the full reply (used by tests and non-streaming callers)."""
        return "".join(self.stream_query(query, user_id))

    # ----- speech to text -----

    def transcribe_audio(self, audio) -> str:
        """Transcribe a recorded WAV (UploadedFile or file-like) with Gemini."""
        data = audio.getvalue() if hasattr(audio, "getvalue") else audio.read()
        if hasattr(audio, "seek"):
            audio.seek(0)
        mime_type = getattr(audio, "type", None) or "audio/wav"
        audio_part = types.Part.from_bytes(data=data, mime_type=mime_type)
        response = self.client.models.generate_content(
            model=MODEL,
            contents=[
                "Transcribe this audio recording verbatim. Return only the spoken text.",
                audio_part,
            ],
        )
        return response.text.strip()

    # ----- text to speech -----

    def synthesize_speech(self, text: str, voice: str | None = None) -> bytes:
        """Speak a reply with Gemini TTS and return WAV bytes."""
        voice_name = voice or DEFAULT_VOICE
        response = self.client.interactions.create(
            model=self.tts_model,
            input=[{"type": "user_input", "content": [{"type": "text", "text": text}]}],
            response_format={"type": "audio"},
            generation_config={"speech_config": [{"voice": voice_name}]},
        )
        audio = getattr(response, "output_audio", None)
        data = getattr(audio, "data", None) if audio is not None else None
        if not data:
            # Fall back to scanning response steps if the convenience property is absent.
            for step in getattr(response, "steps", []) or []:
                for item in getattr(step, "content", []) or []:
                    candidate = getattr(item, "data", None)
                    if candidate and getattr(item, "type", "") == "audio":
                        data = candidate
                        break
                if data:
                    break
        if not data:
            raise RuntimeError("Gemini TTS returned no audio data.")
        return base64.b64decode(data) if isinstance(data, str) else bytes(data)


def resolve_query(submission, transcriber) -> str:
    """Extract a visitor query from a chat submission, transcribing audio if present."""
    if not submission:
        return ""
    text = getattr(submission, "text", "") or ""
    audio = getattr(submission, "audio", None)
    if audio:
        transcript = (transcriber(audio) or "").strip()
        return (text + " " + transcript).strip() if text else transcript
    return text.strip()


# Backwards-compatible alias for earlier imports.
CustomerSupportAIAgent = VoiceAgent
