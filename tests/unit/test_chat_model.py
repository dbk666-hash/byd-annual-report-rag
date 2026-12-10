from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("url_suffix", ["", "/chat/completions", "/chat/completions/"])
def test_siliconflow_accepts_base_and_full_endpoint(offline_config, monkeypatch, url_suffix):
    from rag_project.core import chat_model

    base_url = "https://example.invalid/v1"
    monkeypatch.setattr(chat_model.settings, "siliconflow_base_url", base_url + url_suffix)
    initialize = Mock()
    monkeypatch.setattr(chat_model.chat_models, "init_chat_model", initialize)

    assert chat_model.create_chat_model() is initialize.return_value
    initialize.assert_called_once_with(
        model="Qwen/Qwen3.5-4B",
        model_provider="openai",
        base_url=base_url,
        api_key="test-only",
        extra_body={"enable_thinking": False},
    )


def test_siliconflow_can_enable_thinking_explicitly(offline_config, monkeypatch):
    from rag_project.core import chat_model

    monkeypatch.setattr(chat_model.settings, "siliconflow_enable_thinking", True)
    initialize = Mock()
    monkeypatch.setattr(chat_model.chat_models, "init_chat_model", initialize)

    chat_model.create_chat_model()

    assert initialize.call_args.kwargs["extra_body"] == {"enable_thinking": True}
