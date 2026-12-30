"""Offline tests for agent.py: fake OpenAI client, fake Mem0 memory."""

import json
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent as agent_module  # noqa: E402
from agent import CustomerSupportAIAgent, build_memory_config  # noqa: E402


class FakeMemory:
    """Stands in for mem0.Memory; mimics the Mem0 2.x filters API."""

    def __init__(self, config):
        self.config = config
        self.items = []  # {"memory": str, "user_id": str, "metadata": dict}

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


class FakeCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = self.replies.pop(0) if self.replies else "Default reply"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class FakeTranscriptions:
    def __init__(self, transcripts):
        self.transcripts = list(transcripts)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        text = self.transcripts.pop(0) if self.transcripts else "Transcribed text"
        return SimpleNamespace(text=text)


class FakeOpenAI:
    def __init__(self, replies=None, transcripts=None):
        self.completions = FakeCompletions(replies or [])
        self.transcriptions = FakeTranscriptions(transcripts or [])
        self.chat = SimpleNamespace(completions=self.completions)
        self.audio = SimpleNamespace(transcriptions=self.transcriptions)


def make_agent(replies=None, transcripts=None):
    fake_client = FakeOpenAI(replies, transcripts)
    with mock.patch.object(agent_module, "Memory") as mem_cls, mock.patch.object(
        agent_module, "OpenAI", return_value=fake_client
    ):
        mem_cls.from_config.side_effect = lambda cfg: FakeMemory(cfg)
        obj = CustomerSupportAIAgent(api_key="sk-test")
    return obj, fake_client, obj.memory


class BuildMemoryConfigTests(unittest.TestCase):
    def test_default_host_port(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("QDRANT")}
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = build_memory_config()
        vs = cfg["vector_store"]
        self.assertEqual(vs["provider"], "qdrant")
        self.assertEqual(vs["config"]["host"], "localhost")
        self.assertEqual(vs["config"]["port"], 6333)
        self.assertEqual(cfg["llm"]["config"]["model"], "gpt-4o-mini")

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
    """Settings come from the environment, then from Streamlit secrets."""

    def test_env_wins_over_secret(self):
        with mock.patch.dict(os.environ, {"X_TEST_KEY": "from-env"}), mock.patch.object(
            agent_module, "_streamlit_secret", return_value="from-secret"
        ):
            self.assertEqual(agent_module.setting("X_TEST_KEY"), "from-env")

    def test_secret_used_when_no_env(self):
        os.environ.pop("X_TEST_KEY", None)
        with mock.patch.object(agent_module, "_streamlit_secret", return_value="from-secret"):
            self.assertEqual(agent_module.setting("X_TEST_KEY"), "from-secret")

    def test_default_when_neither(self):
        os.environ.pop("X_TEST_KEY", None)
        with mock.patch.object(agent_module, "_streamlit_secret", return_value=""):
            self.assertEqual(agent_module.setting("X_TEST_KEY", "fallback"), "fallback")

    def test_qdrant_cloud_from_secrets_only(self):
        secrets = {"QDRANT_URL": "https://c.cloud.qdrant.io:6333", "QDRANT_API_KEY": "qk"}
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            agent_module, "_streamlit_secret", side_effect=lambda n: secrets.get(n, "")
        ):
            cfg = build_memory_config()
            target = agent_module.qdrant_target()
        vs = cfg["vector_store"]["config"]
        self.assertEqual(vs["url"], "https://c.cloud.qdrant.io:6333")
        self.assertEqual(vs["api_key"], "qk")
        self.assertEqual(target, "https://c.cloud.qdrant.io:6333")


class SharedMemoryTests(unittest.TestCase):
    def setUp(self):
        agent_module.reset_memory_cache()

    def tearDown(self):
        agent_module.reset_memory_cache()

    def test_embedded_qdrant_opened_once_per_folder(self):
        with mock.patch.dict(os.environ, {"QDRANT_PATH": "/tmp/shared-q"}, clear=False):
            os.environ.pop("QDRANT_URL", None)
            with mock.patch.object(agent_module, "Memory") as mem_cls, mock.patch.object(
                agent_module, "OpenAI"
            ):
                mem_cls.from_config.side_effect = lambda cfg: FakeMemory(cfg)
                a1 = CustomerSupportAIAgent(api_key="sk-test")
                a2 = CustomerSupportAIAgent(api_key="sk-test")

        self.assertEqual(mem_cls.from_config.call_count, 1)
        self.assertIs(a1.memory, a2.memory)

    def test_remote_qdrant_not_cached(self):
        with mock.patch.dict(os.environ, {"QDRANT_URL": "https://x.qdrant.io"}, clear=False):
            os.environ.pop("QDRANT_PATH", None)
            with mock.patch.object(agent_module, "Memory") as mem_cls, mock.patch.object(
                agent_module, "OpenAI"
            ):
                mem_cls.from_config.side_effect = lambda cfg: FakeMemory(cfg)
                CustomerSupportAIAgent(api_key="sk-test")
                CustomerSupportAIAgent(api_key="sk-test")

        self.assertEqual(mem_cls.from_config.call_count, 2)


class HandleQueryTests(unittest.TestCase):
    def test_answer_saved_and_memory_used_in_prompt(self):
        agent, client, mem = make_agent(["Your order ships tomorrow."])
        mem.add("Customer bought a laptop last week", user_id="CUST-1", metadata={})

        answer = agent.handle_query("Where is my order?", user_id="CUST-1")

        self.assertEqual(answer, "Your order ships tomorrow.")
        call = client.completions.calls[0]
        self.assertEqual(call["model"], "gpt-4o-mini")
        prompt = call["messages"][1]["content"]
        self.assertIn("bought a laptop last week", prompt)
        self.assertIn("Where is my order?", prompt)
        self.assertEqual(call["messages"][0]["role"], "system")

        stored = [(it["memory"], it["user_id"]) for it in mem.items[-2:]]
        self.assertEqual(
            stored,
            [("Where is my order?", "CUST-1"), ("Your order ships tomorrow.", "CUST-1")],
        )
        roles = [it["metadata"]["role"] for it in mem.items[-2:]]
        self.assertEqual(roles, ["user", "assistant"])

    def test_other_customers_memory_not_used(self):
        agent, client, mem = make_agent(["ok"])
        mem.add("secret of CUST-2", user_id="CUST-2", metadata={})
        agent.handle_query("hello", user_id="CUST-1")
        prompt = client.completions.calls[0]["messages"][1]["content"]
        self.assertNotIn("secret of CUST-2", prompt)
        self.assertIn("none found", prompt)

    def test_get_memories_scoped_to_user(self):
        agent, _, mem = make_agent()
        mem.add("a", user_id="CUST-1", metadata={})
        mem.add("b", user_id="CUST-2", metadata={})
        got = agent.get_memories(user_id="CUST-1")
        self.assertEqual([m["memory"] for m in got], ["a"])

    def test_old_mem0_signature_fallback(self):
        agent, client, mem = make_agent(["hi there"])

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
        answer = agent.handle_query("question", user_id="CUST-9")
        self.assertEqual(answer, "hi there")
        self.assertIn("old style memory", client.completions.calls[0]["messages"][1]["content"])
        self.assertEqual(len(agent.memory.added), 2)
        self.assertEqual([m["text"] for m in agent.get_memories("CUST-9")], ["old style memory"])


class TranscriptionTests(unittest.TestCase):
    def test_transcribe_audio_uses_transcription_model(self):
        agent, client, _ = make_agent(transcripts=["  Where is my order?  "])
        audio_file = SimpleNamespace(name="voice.wav")

        text = agent.transcribe_audio(audio_file)

        self.assertEqual(text, "Where is my order?")
        call = client.audio.transcriptions.calls[0]
        self.assertEqual(call["model"], "gpt-4o-mini-transcribe")
        self.assertIs(call["file"], audio_file)


class SyntheticDataTests(unittest.TestCase):
    def test_profile_generated_and_stored(self):
        profile = {
            "name": "Asha Rao",
            "recent_order": {"product": "TechGadgets Pro Laptop", "price": "$1,999", "order_number": "TG-5551"},
            "previous_orders": [{"order_number": "TG-5001"}, {"order_number": "TG-5102"}],
        }
        agent, client, mem = make_agent([json.dumps(profile)])
        data = agent.generate_synthetic_data("CUST-3")

        self.assertEqual(data, profile)
        call = client.completions.calls[0]
        self.assertEqual(call["response_format"], {"type": "json_object"})
        self.assertIn("CUST-3", call["messages"][1]["content"])

        self.assertEqual(len(mem.items), 4)  # name + recent_order + 2 previous orders
        self.assertTrue(all(it["user_id"] == "CUST-3" for it in mem.items))
        self.assertTrue(all(it["metadata"]["role"] == "system" for it in mem.items))
        self.assertTrue(any("Asha Rao" in it["memory"] for it in mem.items))


if __name__ == "__main__":
    unittest.main()
