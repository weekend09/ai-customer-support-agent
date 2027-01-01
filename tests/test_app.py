"""UI smoke tests for the voice-only app (no text widgets anywhere)."""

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
import voice_stage  # noqa: E402

APP_FILE = os.path.join(ROOT, "customer_support_agent.py")
CLOUD_ENTRY = os.path.join(ROOT, "streamlit_app.py")
WAV_B64 = base64.b64encode(b"RIFFfake-wav").decode("ascii")
UPLIFT_WAV_B64 = base64.b64encode(b"RIFFfake-uplink-wav").decode("ascii")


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


class VoiceOnlyAppTests(unittest.TestCase):
    def setUp(self):
        agent_module.reset_memory_cache()
        self.addCleanup(agent_module.reset_memory_cache)
        self.fake_models = FakeModels()
        self.fake_genai = SimpleNamespace(
            models=self.fake_models, interactions=FakeInteractions()
        )
        env = {k: v for k, v in os.environ.items() if not k.startswith("QDRANT")}
        env["GEMINI_API_KEY"] = "test-gemini-key"
        self.patches = [
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(agent_module, "Memory"),
            mock.patch.object(agent_module.genai, "Client", return_value=self.fake_genai),
        ]
        for patch in self.patches:
            patch.start()
        self.addCleanup(mock.patch.stopall)
        self.at = AppTest.from_file(APP_FILE, default_timeout=30)

    def assert_no_text_in_ui(self, at):
        """The app must never render written text, chat, or input widgets."""
        for attribute in (
            "title",
            "header",
            "subheader",
            "markdown",
            "caption",
            "text",
            "chat_message",
            "chat_input",
            "text_input",
            "button",
            "pills",
            "warning",
            "info",
            "success",
            "error",
            "exception",
        ):
            self.assertEqual(list(getattr(at, attribute)), [], f"unexpected {attribute}")

    def test_voice_only_stage_renders_without_any_text(self):
        at = self.at
        at.run()
        self.assert_no_text_in_ui(at)
        stage = at.get("bidi_component")
        self.assertEqual(len(stage), 1)
        self.assertEqual(stage[0].key, voice_stage.KEY)
        self.assertNotIn("<button", voice_stage.HTML.lower())

    def test_missing_api_key_renders_only_error_ring(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            at = AppTest.from_file(APP_FILE, default_timeout=30)
            at.run()
        self.assert_no_text_in_ui(at)
        self.assertEqual(len(at.get("bidi_component")), 1)

    def test_voice_turn_transcribes_answers_and_speaks(self):
        at = self.at
        turns = iter(
            [
                {"id": "u-1", "wav": UPLIFT_WAV_B64},
                None,
            ]
        )
        mounted = []

        def fake_stage(**kwargs):
            mounted.append(kwargs)
            return SimpleNamespace(utterance=next(turns, None))

        with mock.patch.object(voice_stage, "_VOICE_STAGE", side_effect=fake_stage):
            at.run()

        self.assert_no_text_in_ui(at)
        self.assertEqual(len(mounted), 2)
        self.assertTrue(mounted[0]["data"]["ready"])
        reply = mounted[1]["data"]
        self.assertTrue(reply["replyId"])
        self.assertEqual(reply["replyFor"], "u-1")
        self.assertEqual(base64.b64decode(reply["reply"]), b"RIFFfake-wav")
        self.assertEqual(len(self.fake_models.calls), 2)
        self.assertIn("What services do you offer?", self.fake_models.calls[1]["contents"])

    def test_rate_limit_shows_visual_error_without_text(self):
        at = self.at
        turns = iter([{"id": "u-2", "wav": UPLIFT_WAV_B64}, None, None])
        with mock.patch.object(
            voice_stage,
            "_VOICE_STAGE",
            side_effect=lambda **kwargs: SimpleNamespace(utterance=next(turns, None)),
        ):
            at.run()
            self.fake_models.error = RateLimitError("429 RESOURCE_EXHAUSTED")
            at.run()
            at.run()

        self.assert_no_text_in_ui(at)
        self.assertEqual(list(at.exception), [])

    def test_cloud_entry_point_runs_the_voice_only_app(self):
        at = AppTest.from_file(CLOUD_ENTRY, default_timeout=30)
        at.run()
        self.assert_no_text_in_ui(at)
        self.assertEqual(len(at.get("bidi_component")), 1)


if __name__ == "__main__":
    unittest.main()
