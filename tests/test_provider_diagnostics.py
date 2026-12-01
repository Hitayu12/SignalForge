"""Regression checks for provider selection in the sidebar connection test."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
TEST_APP = f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n" + '''
import os
from unittest.mock import patch

import streamlit as st
import app

st.session_state.setdefault("test_calls", [])


class FakeGroq:
    provider = "Groq"
    models = ["groq-test-model"]

    def __init__(self, api_key):
        self.enabled = bool(api_key)

    def _chat_json(self, *args, **kwargs):
        st.session_state.setdefault("test_calls", []).append(self.provider)
        if st.session_state.get("test_fail_provider") == self.provider:
            raise RuntimeError("Simulated connection failure")
        return {"ok": True, "model_used": "groq-test-model"}


class FakeWatsonx(FakeGroq):
    provider = "IBM watsonx.ai"
    summarize_error = staticmethod(app.WatsonxReasoningClient.summarize_error)

    def __init__(self, **kwargs):
        self.enabled = True


config = {
    "GROQ_API_KEY": "test-placeholder",
    "WATSONX_API_KEY": "test-placeholder",
    "WATSONX_PROJECT_ID": "test-project",
    "WATSONX_URL": "https://example.invalid",
    "WATSONX_MODEL": "watsonx-test-model",
}
for name in st.session_state.get("test_missing_config", []):
    config[name] = ""

with patch.dict(os.environ, config), patch.object(app, "GroqReasoningClient", FakeGroq), patch.object(app, "WatsonxReasoningClient", FakeWatsonx):
    app.main()
'''


class ProviderDiagnosticsTests(unittest.TestCase):
    def start(self, mode="Collaborative Council (recommended)", provider="Groq"):
        at = AppTest.from_string(TEST_APP, default_timeout=20).run()
        at.selectbox[0].select(mode)
        at.selectbox[1].select(provider)
        at.run()
        self.assertFalse(at.exception)
        return at

    def click_test(self, at):
        next(button for button in at.button if button.label == "Test LLM Connection").click()
        at.run()
        self.assertFalse(at.exception)

    def test_connection_uses_selected_provider_in_both_modes(self):
        for mode in ["Collaborative Council (recommended)", "Single Provider"]:
            for provider in ["Groq", "IBM watsonx.ai"]:
                with self.subTest(mode=mode, provider=provider):
                    at = self.start(mode, provider)
                    self.click_test(at)
                    self.assertEqual(at.session_state["test_calls"], [provider])
                    self.assertTrue(at.success[0].value.startswith(provider + ":"))

    def test_switching_provider_clears_previous_failure(self):
        at = self.start(provider="IBM watsonx.ai")
        at.session_state["test_fail_provider"] = "IBM watsonx.ai"
        self.click_test(at)
        self.assertIn("IBM watsonx.ai", at.error[0].value)

        at.selectbox[1].select("Groq").run()
        self.assertFalse(at.error)
        self.assertIsNone(at.session_state["llm_test_result"])
        self.click_test(at)
        self.assertEqual(at.session_state["test_calls"], ["IBM watsonx.ai", "Groq"])
        self.assertTrue(at.success[0].value.startswith("Groq:"))

    def test_unconfigured_selection_does_not_test_fallback_provider(self):
        for provider, missing in [
            ("Groq", ["GROQ_API_KEY"]),
            ("IBM watsonx.ai", ["WATSONX_API_KEY"]),
        ]:
            with self.subTest(provider=provider):
                at = self.start(provider=provider)
                at.session_state["test_missing_config"] = missing
                at.run()
                self.click_test(at)
                self.assertEqual(at.session_state["test_calls"], [])
                self.assertTrue(at.error[0].value.startswith(provider + ":"))


if __name__ == "__main__":
    unittest.main()
