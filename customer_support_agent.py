"""AI Customer Support Agent with Memory — Streamlit app.

Run with:  streamlit run customer_support_agent.py
"""

import streamlit as st

from agent import (
    RATE_LIMIT_MESSAGE,
    CustomerSupportAIAgent,
    is_rate_limit_error,
    memory_text,
    qdrant_target,
    setting,
)

BUILD = "v2.0 · 30 Dec 2026"

st.set_page_config(page_title="AI Customer Support Agent", page_icon="🛒", layout="wide")
st.title("AI Customer Support Agent with Memory 🛒")
st.caption("Chat with a customer support assistant who remembers your past interactions.")


def report_error(exc: Exception, container=st, prefix: str = "Request failed") -> None:
    """Show a clear rate-limit message or the regular error text."""
    if is_rate_limit_error(exc):
        container.error(RATE_LIMIT_MESSAGE, title="Gemini rate limit reached")
    else:
        container.error(f"{prefix}: {exc}")


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("Setup")
    gemini_api_key = st.text_input(
        "Gemini API key",
        type="password",
        value=setting("GEMINI_API_KEY"),
        help="Or set GEMINI_API_KEY in the environment or in the app's Streamlit secrets.",
    )
    customer_id = st.text_input("Customer ID", placeholder="e.g. CUST-1001")

    st.divider()
    generate_clicked = st.button("Generate Synthetic Data", width="stretch")
    view_profile_clicked = st.button("View Customer Profile", width="stretch")
    view_memory_clicked = st.button("View Memory Info", width="stretch")

    st.divider()
    st.subheader("Voice message")
    audio = st.audio_input(
        "Record a voice message",
        key="voice_audio",
        sample_rate=16000,
        disabled=not gemini_api_key,
        help="Recorded audio is transcribed and placed in the chat box for review.",
    )

    st.caption(BUILD)

# ---------------------------------------------------------------- session state

if "messages" not in st.session_state:
    st.session_state.messages = []
if "previous_customer_id" not in st.session_state:
    st.session_state.previous_customer_id = None
if "customer_data" not in st.session_state:
    st.session_state.customer_data = None
if "agent" not in st.session_state:
    st.session_state.agent = None
if "agent_api_key" not in st.session_state:
    st.session_state.agent_api_key = None

# A new customer gets a fresh chat and profile view.
if customer_id != st.session_state.previous_customer_id:
    st.session_state.messages = []
    st.session_state.previous_customer_id = customer_id
    st.session_state.customer_data = None

# ---------------------------------------------------------------- agent

if not gemini_api_key:
    st.warning("Please enter your Gemini API key to use the customer support agent.")
    st.stop()

if st.session_state.agent is None or st.session_state.agent_api_key != gemini_api_key:
    try:
        with st.spinner("Connecting to the memory store..."):
            st.session_state.agent = CustomerSupportAIAgent(api_key=gemini_api_key)
        st.session_state.agent_api_key = gemini_api_key
    except Exception as exc:
        if is_rate_limit_error(exc):
            report_error(exc)
        else:
            target = qdrant_target()
            if setting("QDRANT_PATH") and not setting("QDRANT_URL"):
                hint = (
                    "The local Qdrant folder is already open in another process or app "
                    "instance. Close the other instance, choose a different QDRANT_PATH, "
                    "or use Qdrant Cloud (QDRANT_URL + QDRANT_API_KEY) for concurrent access."
                )
            else:
                hint = (
                    "Start Qdrant first — see README.md for the Docker command — or set "
                    "QDRANT_PATH to use a local folder."
                )
            st.error(
                f"Could not connect to the memory store (Qdrant at {target}). "
                f"{hint}\n\nError: {exc}"
            )
        st.stop()

agent = st.session_state.agent

# ---------------------------------------------------------------- sidebar actions

if generate_clicked:
    if customer_id:
        try:
            with st.spinner("Generating customer data..."):
                st.session_state.customer_data = agent.generate_synthetic_data(customer_id)
            st.sidebar.success("Synthetic data generated successfully!")
        except Exception as exc:
            report_error(exc, container=st.sidebar, prefix="Could not generate synthetic data")
    else:
        st.sidebar.error("Please enter a customer ID first.")

if view_profile_clicked:
    if st.session_state.customer_data:
        with st.sidebar:
            st.write(f"Customer profile for **{customer_id}**:")
            st.json(st.session_state.customer_data)
    else:
        st.sidebar.info(
            "No customer data generated yet. Click 'Generate Synthetic Data' first."
        )

if view_memory_clicked:
    if customer_id:
        try:
            memories = agent.get_memories(user_id=customer_id)
        except Exception as exc:
            report_error(exc, container=st.sidebar, prefix="Could not read memory")
            memories = []
        if memories:
            with st.sidebar:
                st.write(f"Memory for customer **{customer_id}**:")
                for mem in memories:
                    st.write(f"- {memory_text(mem)}")
        else:
            st.sidebar.info("No memory found for this customer ID.")
    else:
        st.sidebar.error("Please enter a customer ID to view memory info.")

# ---------------------------------------------------------------- voice transcription

audio_id = getattr(audio, "file_id", None) or (id(audio) if audio else None)
if audio and audio_id != st.session_state.get("last_transcribed_audio_id"):
    st.session_state["last_transcribed_audio_id"] = audio_id
    try:
        with st.spinner("Transcribing audio..."):
            transcript = agent.transcribe_audio(audio)
    except Exception as exc:
        report_error(exc, prefix="Could not transcribe the voice message")
    else:
        if transcript:
            st.session_state["chat"] = transcript
            st.session_state["voice_notice"] = (
                "Voice message transcribed — review the text below and press send."
            )
        else:
            st.session_state["voice_notice"] = (
                "No speech was detected in the recording. Please try again."
            )
        st.rerun()

# ---------------------------------------------------------------- chat

if "voice_notice" in st.session_state:
    st.caption(st.session_state.pop("voice_notice"))

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

query = st.chat_input("How can I assist you today?", key="chat")

if query:
    if not customer_id:
        st.error("Please enter a customer ID to start the chat.")
    else:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        try:
            with st.spinner("Thinking..."):
                answer = agent.handle_query(query, user_id=customer_id)
        except Exception as exc:
            answer = None
            report_error(exc, prefix="The assistant could not answer")

        if answer is not None:
            st.session_state.messages.append({"role": "assistant", "content": answer})
            with st.chat_message("assistant"):
                st.markdown(answer)
