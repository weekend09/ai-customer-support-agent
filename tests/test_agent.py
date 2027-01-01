"""Offline tests for agent.py: fake Gemini client, fake Mem0 memory."""

import base64
import os
import sys
import unittest
import uuid
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent as agent_module  # noqa: E402
from agent import (  # noqa: E402
    COLLECTION_NAME,
    DEFAULT_VOICE,
    EMBEDDING_DIMS,
    EMBED_MODEL,
    MODEL,
    SYSTEM_PROMPT,
    TTS_MODEL,
    VoiceAgent,
    build_memory_config,
    is_rate_limit_error,
    memory_enabled,
    resolve_query,
)

WAV_B64 = base64.b64encode(b"RIFFfake-wav").decode("ascii")


class FakeMemory:
    """Stands in for mem0.Memory; mimics the Mem0 2.x filters API."""

    def __init__(self, config):
        self.config = config
        self.items = []

    def search(self, query, filters=None, top_k=20, **kwargs):
        user_id = (filters or {}).get("user_id")
        hits = [{"memory": it["memory"]} for it in self.items if it["user_id"] == user_id]
        return {"results": hits[:top_k]}

    def get_all(self, filters=None, top_k=100, **kwargs):
        user_id = (filters or {}).get("user_id")
        hits = [{"memory": it["memory"]} for it in self.items if it["user_id"] == user_id]
        return {"results": hits[:top_k]}

    def add(self, messages, user_id=None, metadata=None, **kwargs):
        self.items.append(
            {"memory": messages, "user_id": user_id, "metadata": metadata or {}}
        )
        return {"results": [{"memory": messages}]}


class FakeModels:
    def __init__(self, replies=None, error=None):
        self.replies = list(replies or [])
        self.error = error
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.replies.pop(0) if self.replies else "Default reply")

    def generate_content_stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        text = self.replies.pop(0) if self.replies else "Default reply"
        for word in text.split(" "):
            yield SimpleNamespace(text=word + " ")


class FakeInteractions:
    def __init__(self, audio_b64=WAV_B64, error=None):
        self.audio_b64 = audio_b64
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(output_audio=SimpleNamespace(data=self.audio_b64))


class FakeGenAIClient:
    def __init__(self, replies=None, error=None, tts_error=None, api_key=None):
        self.api_key = api_key
        self.models = FakeModels(replies, error)
        self.interactions = FakeInteractions(error=tts_error)


def make_agent(replies=None, error=None, tts_error=None, api_key="test-gemini-key", use_mem0=False):
    fake_client = FakeGenAIClient(replies, error, tts_error, api_key=api_key)
    env = {k: v for k, v in os.environ.items() if not k.startswith("QDRANT")}
    if use_mem0:
        env["QDRANT_PATH"] = f"/tmp/fake-qdrant-{uuid.uuid4().hex}"
    with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
        agent_module, "Memory"
    ) as mem_cls, mock.patch.object(
        agent_module.genai, "Client", return_value=fake_client
    ) as client_cls:
        mem_cls.from_config.side_effect = lambda cfg: FakeMemory(cfg)
        obj = VoiceAgent(api_key=api_key)
    return obj, fake_client, obj.memory, client_cls


class BuildMemoryConfigTests(unittest.TestCase):
    def test_default_host_port_and_gemini_config(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("QDRANT")}
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = build_memory_config("visitor-key")
        vs = cfg["vector_store"]
        self.assertEqual(vs["provider"], "qdrant")
        self.assertEqual(vs["config"]["host"], "localhost")
        self.assertEqual(vs["config"]["port"], 6333)
        self.assertEqual(vs["config"]["collection_name"], COLLECTION_NAME)
        self.assertEqual(vs["config"]["embedding_model_dims"], 768)
        self.assertEqual(cfg["embedder"]["provider"], "gemini")
        self.assertEqual(cfg["embedder"]["config"]["model"], EMBED_MODEL)
        self.assertEqual(cfg["embedder"]["config"]["embedding_dims"], EMBEDDING_DIMS)
        self.assertEqual(cfg["embedder"]["config"]["api_key"], "visitor-key")
        self.assertEqual(cfg["llm"]["provider"], "gemini")
        self.assertEqual(cfg["llm"]["config"]["model"], MODEL)
        self.assertEqual(cfg["llm"]["config"]["api_key"], "visitor-key")

    def test_path_mode(self):
        with mock.patch.dict(os.environ, {"QDRANT_PATH": "/tmp/q"}, clear=False):
            for k in ("QDRANT_URL", "QDRANT_HOST", "QDRANT_PORT"):
                os.environ.pop(k, None)
            cfg = build_memory_config()
        self.assertEqual(cfg["vector_store"]["config"]["path"], "/tmp/q")
        self.assertNotIn("host", cfg["vector_store"]["config"])

    def test_url_mode(self):
        os.environ.pop("QDRANT_PATH", None)
        with mock.patch.dict(
            os.environ, {"QDRANT_URL": "https://x.qdrant.io", "QDRANT_API_KEY": "k"}
        ):
            cfg = build_memory_config()
        self.assertEqual(cfg["vector_store"]["config"]["url"], "https://x.qdrant.io")
        self.assertEqual(cfg["vector_store"]["config"]["api_key"], "k")


class SettingTests(unittest.TestCase):
    def test_env_wins_over_secret(self):
        with mock.patch.dict(os.environ, {"X_TEST_KEY": "from-env"}), mock.patch.object(
            agent_module, "_streamlit_secret", return_value="from-secret"
        ):
            self.assertEqual(agent_module.setting("X_TEST_KEY"), "from-env")

    def test_secret_used_when_no_env(self):
        os.environ.pop("X_TEST_KEY", None)
        with mock.patch.object(agent_module, "_streamlit_secret", return_value="from-secret"):
            self.assertEqual(agent_module.setting("X_TEST_KEY"), "from-secret")

    def test_memory_enabled_only_when_qdrant_configured(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("QDRANT")}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertFalse(memory_enabled())
        with mock.patch.dict(os.environ, {"QDRANT_PATH": "./qdrant_data"}, clear=True):
            self.assertTrue(memory_enabled())


class RateLimitTests(unittest.TestCase):
    def test_detects_429_and_quota_errors(self):
        self.assertTrue(is_rate_limit_error(SimpleNamespace(code=429)))
        self.assertTrue(is_rate_limit_error(SimpleNamespace(response=SimpleNamespace(status_code=429))))
        self.assertTrue(is_rate_limit_error(RuntimeError("RESOURCE_EXHAUSTED: quota exceeded")))
        self.assertFalse(is_rate_limit_error(RuntimeError("connection refused")))


class GroundingTests(unittest.TestCase):
    def test_system_prompt_grounded_in_viable_india(self):
        self.assertIn("Viable India", SYSTEM_PROMPT)
        self.assertIn("viableindia.com", SYSTEM_PROMPT)
        self.assertIn("Smart governance", SYSTEM_PROMPT)
        self.assertIn("Examination Portal with AI", SYSTEM_PROMPT)
        self.assertIn("info@viableindia.com", SYSTEM_PROMPT)
        self.assertNotIn("TechGadgets", SYSTEM_PROMPT)

    def test_client_uses_v1beta_for_tts(self):
        _, _, _, client_cls = make_agent()
        self.assertEqual(client_cls.call_args.kwargs["http_options"], {"api_version": "v1beta"})
        self.assertNotEqual(os.environ.get("GEMINI_API_KEY"), "test-gemini-key")


class MemoryBackendTests(unittest.TestCase):
    def setUp(self):
        agent_module.reset_memory_cache()

    def tearDown(self):
        agent_module.reset_memory_cache()

    def test_no_qdrant_uses_session_history(self):
        agent, _, mem, _ = make_agent(["Hello there."], use_mem0=False)
        self.assertIsNone(mem)
        answer = agent.handle_query("Hi", user_id="V-1")
        self.assertEqual(answer, "Hello there. ")
        self.assertEqual(len(agent.get_memories("V-1")), 1)
        self.assertIn("Hello there.", agent.get_memories("V-1")[0]["memory"])
        self.assertEqual(agent.get_memories("V-2"), [])

    def test_embedded_qdrant_opened_once_per_folder(self):
        with mock.patch.dict(os.environ, {"QDRANT_PATH": "/tmp/shared-q"}, clear=False):
            os.environ.pop("QDRANT_URL", None)
            with mock.patch.object(agent_module, "Memory") as mem_cls, mock.patch.object(
                agent_module.genai, "Client"
            ):
                mem_cls.from_config.side_effect = lambda cfg: FakeMemory(cfg)
                a1 = VoiceAgent(api_key="sk-ignored")
                a2 = VoiceAgent(api_key="sk-ignored")

        self.assertEqual(mem_cls.from_config.call_count, 1)
        self.assertIs(a1.memory, a2.memory)

    def test_remote_qdrant_not_cached(self):
        with mock.patch.dict(os.environ, {"QDRANT_URL": "https://x.qdrant.io"}, clear=False):
            os.environ.pop("QDRANT_PATH", None)
            with mock.patch.object(agent_module, "Memory") as mem_cls, mock.patch.object(
                agent_module.genai, "Client"
            ):
                mem_cls.from_config.side_effect = lambda cfg: FakeMemory(cfg)
                VoiceAgent(api_key="sk-ignored")
                VoiceAgent(api_key="sk-ignored")

        self.assertEqual(mem_cls.from_config.call_count, 2)


class HandleQueryTests(unittest.TestCase):
    def test_answer_saved_and_memory_used_in_prompt(self):
        agent, client, mem, _ = make_agent(["We work in smart governance."], use_mem0=True)
        mem.add("Visitor is interested in citizen portals", user_id="V-1", metadata={})

        answer = agent.handle_query("Do you build citizen portals?", user_id="V-1")

        self.assertIn("smart governance", answer)
        call = client.models.calls[0]
        self.assertEqual(call["model"], MODEL)
        self.assertEqual(call["config"].system_instruction, SYSTEM_PROMPT)
        self.assertIn("citizen portals", call["contents"])
        self.assertIn("Do you build citizen portals?", call["contents"])
        stored = [(it["memory"], it["user_id"]) for it in mem.items[-2:]]
        self.assertEqual(stored[0][0], "Do you build citizen portals?")
        self.assertEqual(stored[0][1], "V-1")
        self.assertEqual([it["metadata"]["role"] for it in mem.items[-2:]], ["user", "assistant"])

    def test_other_visitors_memory_not_used(self):
        agent, client, mem, _ = make_agent(["ok"], use_mem0=True)
        mem.add("private note of V-2", user_id="V-2", metadata={})
        agent.handle_query("hello", user_id="V-1")
        contents = client.models.calls[0]["contents"]
        self.assertNotIn("private note of V-2", contents)
        self.assertIn("none found", contents)

    def test_get_memories_scoped_to_user(self):
        agent, _, mem, _ = make_agent(use_mem0=True)
        mem.add("a", user_id="V-1", metadata={})
        mem.add("b", user_id="V-2", metadata={})
        self.assertEqual([m["memory"] for m in agent.get_memories("V-1")], ["a"])

    def test_old_mem0_signature_fallback(self):
        agent, client, _, _ = make_agent(["hi there"], use_mem0=True)

        class OldMemory:
            def __init__(self):
                self.added = []

            def search(self, query, user_id=None, limit=5):
                if user_id is None:
                    raise TypeError("missing user_id")
                return [{"text": "old style memory"}]

            def get_all(self, user_id=None):
                return [{"text": "old style memory"}]

            def add(self, messages, user_id=None, metadata=None):
                self.added.append((messages, user_id))

        agent.memory = OldMemory()
        answer = agent.handle_query("question", user_id="V-9")
        self.assertEqual(answer, "hi there ")
        self.assertIn("old style memory", client.models.calls[0]["contents"])
        self.assertEqual(len(agent.memory.added), 2)
        self.assertEqual([m["text"] for m in agent.get_memories("V-9")], ["old style memory"])


class VoiceTests(unittest.TestCase):
    def test_transcribe_audio_uses_gemini_with_wav_part(self):
        agent, client, _, _ = make_agent(["  What services do you offer?  "])
        audio = SimpleNamespace(getvalue=lambda: b"RIFFfake-wav", seek=lambda _: None)

        text = agent.transcribe_audio(audio)

        self.assertEqual(text, "What services do you offer?")
        call = client.models.calls[0]
        self.assertEqual(call["model"], MODEL)
        parts = call["contents"]
        self.assertIsInstance(parts[1], agent_module.types.Part)
        self.assertEqual(parts[1].inline_data.mime_type, "audio/wav")
        self.assertEqual(parts[1].inline_data.data, b"RIFFfake-wav")

    def test_synthesize_speech_returns_wav_bytes(self):
        agent, client, _, _ = make_agent([])
        audio = agent.synthesize_speech("Hello from Viable India.", voice="Aoede")

        self.assertEqual(audio, b"RIFFfake-wav")
        call = client.interactions.calls[0]
        self.assertEqual(call["model"], TTS_MODEL)
        self.assertEqual(call["response_format"], {"type": "audio"})
        self.assertEqual(call["generation_config"], {"speech_config": [{"voice": "Aoede"}]})
        self.assertEqual(call["input"][0]["content"][0]["text"], "Hello from Viable India.")

    def test_synthesize_speech_uses_default_voice(self):
        agent, client, _, _ = make_agent([])
        agent.synthesize_speech("Hi")
        self.assertEqual(
            client.interactions.calls[0]["generation_config"],
            {"speech_config": [{"voice": DEFAULT_VOICE}]},
        )

    def test_synthesize_speech_raises_when_no_audio(self):
        agent, _, _, _ = make_agent([], tts_error=RuntimeError("no audio"))
        with self.assertRaises(RuntimeError):
            agent.synthesize_speech("Hi")


class ResolveQueryTests(unittest.TestCase):
    def test_text_only(self):
        self.assertEqual(
            resolve_query(SimpleNamespace(text="  Hello  ", audio=None), lambda _: ""),
            "Hello",
        )

    def test_audio_only_transcribed(self):
        audio = object()
        self.assertEqual(
            resolve_query(SimpleNamespace(text="", audio=audio), lambda a: "  Tell me about services  "),
            "Tell me about services",
        )

    def test_text_and_audio_combined(self):
        audio = object()
        self.assertEqual(
            resolve_query(SimpleNamespace(text="More on", audio=audio), lambda a: "AI and automation"),
            "More on AI and automation",
        )

    def test_silent_recording_returns_empty(self):
        self.assertEqual(
            resolve_query(SimpleNamespace(text="", audio=object()), lambda a: "  "),
            "",
        )

    def test_no_submission(self):
        self.assertEqual(resolve_query(None, lambda a: "unused"), "")


if __name__ == "__main__":
    unittest.main()
