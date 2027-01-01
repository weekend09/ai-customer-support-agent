"""Viable India voice-only agent — no written text in the UI.

Tap the single microphone button once, then just talk. The microphone stays on,
detects each utterance, and speaks the reply back automatically. Nothing is
transcribed or printed on screen.

Run with:  streamlit run customer_support_agent.py
"""

from __future__ import annotations

import base64
import io
import logging
import uuid

import streamlit as st

from agent import DEFAULT_VOICE, VoiceAgent, is_rate_limit_error, setting
from voice_stage import KEY as VOICE_KEY, render_voice_stage

LOGGER = logging.getLogger(__name__)
VISITOR_ID = "web-visitor"

st.set_page_config(
    page_title="Viable India · Voice agent",
    page_icon=":material/record_voice_over:",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.session_state.setdefault("agent", None)
st.session_state.setdefault("agent_api_key", None)
st.session_state.setdefault("last_voice_reply", None)

api_key = setting("GEMINI_API_KEY")

if not api_key:
    LOGGER.warning("GEMINI_API_KEY is not set; voice agent cannot start.")
    render_voice_stage(ready=False, active=False)
    st.stop()

if st.session_state.agent is None or st.session_state.agent_api_key != api_key:
    try:
        st.session_state.agent = VoiceAgent(api_key=api_key)
        st.session_state.agent_api_key = api_key
    except Exception:
        LOGGER.exception("Could not start Viable India voice agent")
        render_voice_stage(ready=False, active=False, error=True)
        st.stop()

agent: VoiceAgent = st.session_state.agent
reply = st.session_state.last_voice_reply or {}
active = bool((st.session_state.get(VOICE_KEY) or {}).get("active", False))
error = bool(st.session_state.pop("voice_error", False))

result = render_voice_stage(
    ready=True,
    active=active,
    reply=reply.get("audio", ""),
    reply_id=reply.get("id", ""),
    reply_for=reply.get("for", ""),
    error=error,
)

utterance = getattr(result, "utterance", None)
if isinstance(utterance, dict) and utterance.get("wav"):
    utterance_id = str(utterance.get("id") or uuid.uuid4().hex)
    try:
        audio = io.BytesIO(base64.b64decode(utterance["wav"]))
        audio.type = "audio/wav"  # type: ignore[attr-defined]
        query = agent.transcribe_audio(audio)
        if query:
            answer = agent.handle_query(query, user_id=VISITOR_ID)
            if answer:
                wav = agent.synthesize_speech(answer, voice=DEFAULT_VOICE)
                st.session_state.last_voice_reply = {
                    "audio": base64.b64encode(wav).decode("ascii"),
                    "id": uuid.uuid4().hex,
                    "for": utterance_id,
                }
                st.rerun()
    except Exception as exc:
        if is_rate_limit_error(exc):
            LOGGER.warning("Gemini rate limit reached: %s", exc)
        else:
            LOGGER.exception("Voice turn failed")
        st.session_state["voice_error"] = True
        st.rerun()
