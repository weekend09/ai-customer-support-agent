"""UI smoke test: drives the Streamlit app with AppTest, fake Gemini and fake memory."""

import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import agent as agent_module  # noqa: E402

APP_FILE = os.path.join(ROOT, "customer_support_agent.py")

PROFILE = {
    "name": "Asha Rao",
    "recent_order": {"product": "Pro Laptop", "price": "$1,999", "order_number": "TG-1"},
    "previous_orders": [{"order_number": "TG-2"}],
}


class FakeMemory:
    def __init__(self, config):
        self.config = config
        self.items = []

    def search(self, query, filters=None, top_k=20, **kwargs):
        user_id = (filters or {}).get("user_id")
        hits = [{"memory": i["memory"]} for i in self.items if i["user_id"] == user_id]
        return {"results": hits[:top_k]}

    def get_all(self, filters=None, top_k=100, **kwargs):
        user_id = (filters or {}).get("user_id")
        hits = [{"memory": i["memory"]} for i in self.items if i["user_id"] == user_id]
        return {"results": hits[:top_k]}

    def add(self, messages, user_id=None, metadata=None, **kwargs):
        self.items.append(
            {"memory": messages, "user_id": user_id, "metadata": metadata or {}}
        )
        return {"results": []}


class FakeModels:
    def __init__(self):
        self.error = None
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        config = kwargs.get("config")
        if config is not None and getattr(config, "response_mime_type", None) == "application/json":
            text = json.dumps(PROFILE)
        elif isinstance(kwargs.get("contents"), list):  # audio transcription
            text = "Where is my order?"
        else:
            text = "Your Pro Laptop arrives in 2 days."
        return SimpleNamespace(text=text)


class RateLimitError(Exception):
    code = 429


class AppFlowTests(unittest.TestCase):
    def setUp(self):
        agent_module.reset_memory_cache()
        self.addCleanup(agent_module.reset_memory_cache)
        self.fake_models = FakeModels()
        self.fake_genai = SimpleNamespace(models=self.fake_models)
        # The app fills the key field from GEMINI_API_KEY; restore env after each test.
        self.patches = [
            mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}),
            mock.patch.object(agent_module, "Memory"),
            mock.patch.object(agent_module.genai, "Client", return_value=self.fake_genai),
        ]
        self.patches[0].start()
        mem_cls = self.patches[1].start()
        self.patches[2].start()
        mem_cls.from_config.side_effect = lambda cfg: FakeMemory(cfg)
        self.addCleanup(mock.patch.stopall)
        self.at = AppTest.from_file(APP_FILE, default_timeout=30)

    def test_full_flow(self):
        at = self.at
        at.run()
        self.assertTrue(any("Gemini API key" in w.value for w in at.warning))

        at.sidebar.text_input[0].set_value("test-gemini-key").run()
        self.assertEqual(list(at.error), [])

        at.sidebar.text_input[1].set_value("CUST-1001").run()

        at.sidebar.button[0].click().run()  # Generate Synthetic Data
        self.assertTrue(any("generated successfully" in s.value for s in at.sidebar.success))

        at.sidebar.button[1].click().run()  # View Customer Profile
        self.assertEqual(len(at.sidebar.json), 1)

        at.sidebar.button[2].click().run()  # View Memory Info
        lines = [m.value for m in at.sidebar.markdown if m.value.startswith("- ")]
        self.assertTrue(any("Asha Rao" in line for line in lines))

        at.chat_input[0].set_value("Where is my order?").run()
        self.assertEqual(list(at.error), [])
        self.assertEqual(
            [m.markdown[0].value for m in at.chat_message],
            ["Where is my order?", "Your Pro Laptop arrives in 2 days."],
        )

    def test_voice_message_transcribed_into_chat_input(self):
        at = self.at
        at.run()
        at.sidebar.text_input[0].set_value("test-gemini-key").run()
        at.sidebar.text_input[1].set_value("CUST-1001").run()

        at.sidebar.audio_input[0].upload("voice.wav", b"RIFFfake-wav").run()

        self.assertIsNotNone(at.session_state.get("last_transcribed_audio_id"))
        self.assertEqual(at.chat_input[0].value, "Where is my order?")
        self.assertTrue(
            any("Voice message transcribed" in c.value for c in at.caption)
        )
        self.assertEqual(list(at.error), [])
        self.assertEqual(list(at.exception), [])

        at.chat_input[0].set_value("Where is my order?").run()
        self.assertEqual(
            [m.markdown[0].value for m in at.chat_message],
            ["Where is my order?", "Your Pro Laptop arrives in 2 days."],
        )

    def test_rate_limit_error_shows_clear_message(self):
        at = self.at
        at.run()
        at.sidebar.text_input[0].set_value("test-gemini-key").run()
        at.sidebar.text_input[1].set_value("CUST-1001").run()

        self.fake_models.error = RateLimitError("429 RESOURCE_EXHAUSTED")
        at.chat_input[0].set_value("Where is my order?").run()

        self.assertTrue(any("429" in e.value for e in at.error))
        self.assertTrue(any("Rate limit reached" in e.value for e in at.error))
        self.assertEqual(list(at.exception), [])

    def test_chat_without_customer_id_shows_error(self):
        at = self.at
        at.run()
        at.sidebar.text_input[0].set_value("test-gemini-key").run()
        at.chat_input[0].set_value("hello").run()
        self.assertTrue(any("customer ID" in e.value for e in at.error))

    def test_switching_customer_clears_chat(self):
        at = self.at
        at.run()
        at.sidebar.text_input[0].set_value("test-gemini-key").run()
        at.sidebar.text_input[1].set_value("CUST-1").run()
        at.chat_input[0].set_value("hi").run()
        self.assertEqual(len(at.chat_message), 2)
        at.sidebar.text_input[1].set_value("CUST-2").run()
        self.assertEqual(len(at.chat_message), 0)

    def test_streamlit_cloud_entry_point_runs_the_same_app(self):
        at = AppTest.from_file(os.path.join(ROOT, "streamlit_app.py"), default_timeout=30)
        at.run()
        self.assertTrue(any("AI Customer Support Agent" in t.value for t in at.title))
        self.assertTrue(any("Gemini API key" in w.value for w in at.warning))


if __name__ == "__main__":
    unittest.main()
