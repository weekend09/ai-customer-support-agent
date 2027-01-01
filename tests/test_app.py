"""UI smoke tests: drive the Streamlit app with AppTest, fake Gemini and fake memory."""

import base64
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
WAV_B64 = base64.b64encode(b"RIFFfake-wav").decode("ascii")


class FakeModels:
    def __init__(self):
        self.error = None
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        if isinstance(kwargs.get("contents"), list):  # audio transcription
            return SimpleNamespace(text="What services do you offer?")
        return SimpleNamespace(text="Unsupported request")

    def generate_content_stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        reply = "We offer smart governance, AI and automation, and product engineering."
        for word in reply.split(" "):
            yield SimpleNamespace(text=word + " ")


class FakeInteractions:
    def create(self, **kwargs):
        return SimpleNamespace(output_audio=SimpleNamespace(data=WAV_B64))


class RateLimitError(Exception):
    code = 429


class AppFlowTests(unittest.TestCase):
    def setUp(self):
        agent_module.reset_memory_cache()
        self.addCleanup(agent_module.reset_memory_cache)
        self.fake_models = FakeModels()
        self.fake_genai = SimpleNamespace(
            models=self.fake_models, interactions=FakeInteractions()
        )
        env = {k: v for k, v in os.environ.items() if not k.startswith("QDRANT")}
        env["GEMINI_API_KEY"] = ""
        self.patches = [
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(agent_module, "Memory"),
            mock.patch.object(agent_module.genai, "Client", return_value=self.fake_genai),
        ]
        for patch in self.patches:
            patch.start()
        self.addCleanup(mock.patch.stopall)
        self.at = AppTest.from_file(APP_FILE, default_timeout=30)

    def test_initial_warning_and_api_key_setup(self):
        at = self.at
        at.run()
        self.assertTrue(any("Gemini API key" in w.value for w in at.warning))
        self.assertEqual(list(at.error), [])

        at.sidebar.text_input(key="api_key").set_value("test-gemini-key").run()
        self.assertEqual(list(at.error), [])

    def test_chat_reply_and_voice_playback(self):
        at = self.at
        at.run()
        at.sidebar.text_input(key="api_key").set_value("test-gemini-key").run()
        at.chat_input[0].set_value("What services do you offer?").run()

        self.assertEqual(list(at.error), [])
        self.assertEqual(
            [m.markdown[0].value for m in at.chat_message],
            [
                "What services do you offer?",
                "We offer smart governance, AI and automation, and product engineering.",
            ],
        )
        self.assertGreaterEqual(len(at.get("audio")), 1)

    def test_rate_limit_error_shows_clear_message(self):
        at = self.at
        at.run()
        at.sidebar.text_input(key="api_key").set_value("test-gemini-key").run()

        self.fake_models.error = RateLimitError("429 RESOURCE_EXHAUSTED")
        at.chat_input[0].set_value("Hello").run()

        self.assertTrue(any("429" in e.value for e in at.error))
        self.assertTrue(any("Rate limit reached" in e.value for e in at.error))
        self.assertEqual(list(at.exception), [])

    def test_guided_enquiry_flow(self):
        at = self.at
        at.run()
        at.sidebar.text_input(key="api_key").set_value("test-gemini-key").run()
        at.sidebar.toggle(key="enquiry_mode").set_value(True).run()
        self.assertTrue(any("full name" in h.value.lower() for h in at.subheader))

        answers = [
            "Asha Rao",
            "Andhra Pradesh Government",
            "asha@example.org",
            "+91 98765 43210",
            "Government",
            "A citizen grievance tracking portal.",
        ]
        for answer in answers:
            at.chat_input[0].set_value(answer).run()

        self.assertTrue(any("Review your enquiry" in h.value for h in at.subheader))
        self.assertTrue(any("Asha Rao" in m.value for m in at.markdown))
        self.assertEqual(len(at.link_button), 1)
        self.assertTrue(at.link_button[0].url.startswith("mailto:info@viableindia.com"))
        self.assertEqual(list(at.error), [])

    def test_switching_visitor_clears_chat(self):
        at = self.at
        at.run()
        at.sidebar.text_input(key="api_key").set_value("test-gemini-key").run()
        at.chat_input[0].set_value("Hello").run()
        self.assertEqual(len(at.chat_message), 2)
        at.sidebar.text_input(key="visitor_id").set_value("V-2").run()
        self.assertEqual(len(at.chat_message), 0)

    def test_streamlit_cloud_entry_point_runs_the_same_app(self):
        at = AppTest.from_file(os.path.join(ROOT, "streamlit_app.py"), default_timeout=30)
        at.run()
        self.assertTrue(any("Viable India voice agent" in t.value for t in at.title))
        self.assertTrue(any("Gemini API key" in w.value for w in at.warning))


if __name__ == "__main__":
    unittest.main()
