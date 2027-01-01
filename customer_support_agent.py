"""Viable India voice agent — Streamlit app.

Run with:  streamlit run customer_support_agent.py
"""

from __future__ import annotations

import urllib.parse

import streamlit as st

from agent import (
    DEFAULT_VOICE,
    RATE_LIMIT_MESSAGE,
    VOICES,
    VoiceAgent,
    is_rate_limit_error,
    resolve_query,
    memory_text,
    qdrant_target,
    setting,
)
from viable_india_knowledge import (
    ADDRESS,
    CONTACT_EMAIL,
    CONTACT_PHONE,
    DOMAINS,
    ENQUIRY_STEPS,
    FOUNDER,
    LOGO_PATH,
    PHILOSOPHY,
    PROJECTS,
    SERVICES,
    SOCIALS,
    START_SUGGESTIONS,
    TAGLINE,
    VISION,
    WEBSITE_URL,
)

BUILD = "v3.0 · Viable India voice agent"

st.set_page_config(
    page_title="Viable India · Voice agent",
    page_icon=":material/record_voice_over:",
    layout="centered",
)

st.logo(LOGO_PATH, size="medium")

st.title("Viable India voice agent", icon=":material/record_voice_over:")
st.caption(
    f"Speak or type — grounded in {WEBSITE_URL}. {TAGLINE}."
)


def report_error(exc: Exception, container=st, prefix: str = "Request failed") -> None:
    """Show a clear rate-limit message or the regular error text."""
    if is_rate_limit_error(exc):
        container.error(RATE_LIMIT_MESSAGE, title="Gemini rate limit reached")
    else:
        container.error(f"{prefix}: {exc}")


def mailto_link(answers: dict) -> str:
    """Build a prefilled email to Viable India from the enquiry answers."""
    subject = f"Project enquiry — {answers.get('Domain', 'General')}"
    body = "\n".join(f"{name}: {answers.get(name, '')}" for name, _ in ENQUIRY_STEPS[:-1])
    return "mailto:" + urllib.parse.quote(
        f"{CONTACT_EMAIL}?subject={subject}&body={body}", safe=":@?=&"
    )


# ---------------------------------------------------------------- session state

st.session_state.setdefault("messages", [])
st.session_state.setdefault("agent", None)
st.session_state.setdefault("agent_api_key", None)
st.session_state.setdefault("previous_visitor_id", None)
st.session_state.setdefault("enquiry", {"step": 0, "answers": {}, "started": False})


def new_conversation() -> None:
    st.session_state.messages = []
    st.session_state.enquiry = {"step": 0, "answers": {}, "started": False}


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.caption(TAGLINE)
    gemini_api_key = st.text_input(
        "Gemini API key",
        type="password",
        value=setting("GEMINI_API_KEY"),
        key="api_key",
        help="Or set GEMINI_API_KEY in the environment or Streamlit secrets.",
    )
    visitor_id = st.text_input(
        "Visitor ID",
        placeholder="Default: web-visitor",
        key="visitor_id",
        help="Optional. Keeps your conversation history separate from other visitors.",
    )
    uid = visitor_id.strip() or "web-visitor"

    if uid != st.session_state.previous_visitor_id:
        new_conversation()
        st.session_state.previous_visitor_id = uid

    st.subheader("Voice settings")
    voice_replies = st.toggle("Voice replies", value=True, key="voice_replies")
    voice = st.selectbox("Voice", VOICES, index=VOICES.index(DEFAULT_VOICE), key="voice")
    autoplay = st.toggle("Autoplay voice replies", value=False, key="autoplay")

    st.subheader("Project enquiry")
    enquiry_mode = st.toggle("Guided 7-step enquiry", value=False, key="enquiry_mode")

    st.button(
        "New conversation",
        icon=":material/refresh:",
        width="stretch",
        on_click=new_conversation,
    )
    view_memory_clicked = st.button(
        "View conversation memory",
        icon=":material/psychology:",
        width="stretch",
    )

    with st.expander("Browse Viable India", icon=":material/menu_book:", on_change="rerun") as browse:
        if browse.open:
            tab_about, tab_services, tab_domains, tab_projects, tab_contact = st.tabs(
                ["About", "Services", "Domains", "Projects", "Contact"]
            )
            with tab_about:
                st.markdown(
                    "**Research. Innovate. Engineer. Transform.**  \n"
                    "AI-driven technology and innovation for governments, enterprises, "
                    "institutions and businesses."
                )
                st.markdown(f"**Vision:** {VISION}")
                st.caption(f"{FOUNDER['name']} — {FOUNDER['title']}")
                with st.expander("Our philosophy"):
                    for name, desc in PHILOSOPHY:
                        st.markdown(f"**{name}:** {desc}")
            with tab_services:
                for service in SERVICES:
                    st.markdown(f"**{service['name']}** — {service['summary']}")
                    st.caption("Focus: " + ", ".join(service["focus_areas"]))
            with tab_domains:
                for name, desc in DOMAINS:
                    st.markdown(f"**{name}** — {desc}")
            with tab_projects:
                for project in PROJECTS:
                    st.markdown(
                        f"**{project['name']}** ({project['domain']}, {project['status']})"
                    )
                    st.write(project["summary"])
                    st.caption("Features: " + ", ".join(project["features"]))
            with tab_contact:
                st.markdown(f"**General enquiries:** {CONTACT_EMAIL}")
                st.markdown(f"**Phone:** {CONTACT_PHONE}")
                st.caption(ADDRESS)
                st.caption(f"Facebook · Instagram: {SOCIALS['Facebook']} · {SOCIALS['Instagram']}")
                st.caption("Privacy and Terms are available on viableindia.com.")

    if view_memory_clicked:
        if st.session_state.agent is None:
            st.info("Enter your Gemini API key first to view stored memory.")
        else:
            memories = st.session_state.agent.get_memories(user_id=uid)
            st.caption(f"Memory for **{uid}** ({len(memories)} items):")
            for mem in memories[-10:]:
                st.write(f"- {memory_text(mem)}")

    st.caption(BUILD)

# ---------------------------------------------------------------- agent

if not gemini_api_key:
    st.warning(
        "Enter your Gemini API key in the sidebar to start speaking with the agent.",
        icon=":material/key:",
    )
    st.stop()

if st.session_state.agent is None or st.session_state.agent_api_key != gemini_api_key:
    try:
        with st.spinner("Connecting to Viable India's voice agent..."):
            st.session_state.agent = VoiceAgent(api_key=gemini_api_key)
        st.session_state.agent_api_key = gemini_api_key
    except Exception as exc:
        if is_rate_limit_error(exc):
            report_error(exc)
        else:
            target = qdrant_target()
            hint = (
                "The local Qdrant folder is already open in another process. Close the "
                "other instance, choose a different QDRANT_PATH, or remove QDRANT_PATH "
                "to use built-in session memory."
                if setting("QDRANT_PATH") and not setting("QDRANT_URL")
                else "Start Qdrant first — see README.md — or remove QDRANT_* settings "
                "to use built-in session memory."
            )
            st.error(
                f"Could not connect to the memory store (Qdrant at {target}). "
                f"{hint}\n\nError: {exc}"
            )
        st.stop()

agent = st.session_state.agent

# ---------------------------------------------------------------- shared input

submission = st.chat_input(
    "Ask about Viable India, or tap the mic to speak",
    accept_audio=True,
    key="chat",
    submit_mode="stop",
)

query = ""
if submission:
    try:
        with st.spinner("Listening..."):
            query = resolve_query(submission, agent.transcribe_audio)
    except Exception as exc:
        report_error(exc, prefix="Could not transcribe the voice message")
        st.stop()
    if submission.audio and not query:
        st.caption("No speech was detected in the recording. Please try again.")
        st.stop()

# ---------------------------------------------------------------- guided enquiry

if enquiry_mode:
    enquiry = st.session_state.enquiry
    step = min(enquiry["step"], len(ENQUIRY_STEPS) - 1)
    st.progress((step + 1) / len(ENQUIRY_STEPS), text=f"Step {step + 1} of {len(ENQUIRY_STEPS)}")
    st.info("Tell us about your project. You can speak or type each answer.", icon=":material/mic:")

    if query and step < len(ENQUIRY_STEPS) - 1:
        field_name, _ = ENQUIRY_STEPS[step]
        enquiry["answers"][field_name] = query
        enquiry["step"] = step + 1
        enquiry["started"] = True
        st.rerun()

    if step >= len(ENQUIRY_STEPS) - 1 and enquiry["started"]:
        st.subheader("Review your enquiry", icon=":material/fact_check:")
        for i, (name, _) in enumerate(ENQUIRY_STEPS[:-1]):
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.write(enquiry["answers"].get(name, "—"))
                st.button(
                    "Edit",
                    key=f"edit_step_{i}",
                    on_click=lambda idx=i: st.session_state.enquiry.update(step=idx),
                )
        st.caption(
            "This does not create a binding agreement. Scope, timeline and pricing "
            "are agreed separately in writing."
        )
        st.link_button(
            "Send enquiry by email",
            mailto_link(enquiry["answers"]),
            icon=":material/send:",
            width="stretch",
        )
        st.caption(f"Or email {CONTACT_EMAIL} / call {CONTACT_PHONE}")
    else:
        field_name, question = ENQUIRY_STEPS[step]
        st.subheader(question)
        if enquiry["answers"]:
            st.caption("Press Edit on the review step to change an earlier answer.")
    st.stop()

# ---------------------------------------------------------------- chat

if not st.session_state.messages and not query:
    suggestion_slot = st.empty()
    with suggestion_slot.container():
        picked = st.pills(
            "Try asking",
            list(START_SUGGESTIONS),
            label_visibility="collapsed",
            key="start_suggestions",
        )
    if picked:
        query = START_SUGGESTIONS[picked]
        suggestion_slot.empty()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("audio"):
            st.audio(
                msg["audio"],
                format="audio/wav",
                alt="Spoken reply from the Viable India voice agent",
            )

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant", avatar=":material/record_voice_over:"):
        try:
            with st.spinner("Thinking..."):
                answer = st.write_stream(agent.stream_query(query, user_id=uid))
        except Exception as exc:
            report_error(exc, prefix="The assistant could not answer")
            answer = None

        audio_bytes = None
        if answer and voice_replies:
            try:
                with st.spinner("Preparing voice reply..."):
                    audio_bytes = agent.synthesize_speech(answer, voice=voice)
                st.audio(
                    audio_bytes,
                    format="audio/wav",
                    autoplay=autoplay,
                    alt="Spoken reply from the Viable India voice agent",
                )
            except Exception as exc:
                if is_rate_limit_error(exc):
                    report_error(exc, prefix="Voice reply failed")
                else:
                    st.caption(
                        "Voice playback is unavailable right now — the written reply "
                        "above is ready."
                    )

    if answer:
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "audio": audio_bytes}
        )
