"""Pin down how litellm maps our request params (guards future litellm bumps). Offline."""

import importlib.metadata

import pytest

from src.llm_transcribe.llm_client import LLMClient


def test_litellm_pinned_version():
    assert importlib.metadata.version("litellm") == "1.109.1"


@pytest.mark.parametrize(
    "model, effort, thinking",
    [
        # Gemini 3+: --effort maps to thinkingLevel
        ("gemini/gemini-3.1-pro-preview", "medium", {"thinkingLevel": "medium"}),
        ("gemini/gemini-4-argon", "high", {"thinkingLevel": "high"}),
        ("gemini/gemini-4-argon", "low", {"thinkingLevel": "low"}),
        ("gemini/gemini-3-flash-preview", "minimal", {"thinkingLevel": "minimal"}),
        # Gemini 2.5: --effort still maps to a thinkingBudget
        ("gemini/gemini-2.5-flash", "low", {"thinkingBudget": 1024}),
        ("gemini/gemini-2.5-pro", "medium", {"thinkingBudget": 2048}),
    ],
)
def test_effective_thinking_config(model, effort, thinking):
    params = LLMClient(model, effort).effective_request_params()
    for key, value in thinking.items():
        assert params["thinkingConfig"][key] == value
    assert params["max_output_tokens"] == 24576
    assert "temperature" not in params


def test_temperature_option_mapped_for_models_that_use_it():
    params = LLMClient("gemini/gemini-3.1-pro-preview", "medium", temperature=0.1).effective_request_params()
    assert params["temperature"] == 0.1
    params = LLMClient("gemini/gemini-4-argon", "low", temperature=0.1).effective_request_params()
    assert "temperature" not in params


@pytest.mark.parametrize("mime", ["audio/wav", "audio/flac"])
def test_audio_part_becomes_inline_data(mime):
    from litellm.llms.vertex_ai.gemini.transformation import _gemini_convert_messages_with_history

    messages = LLMClient("gemini/gemini-4-argon", "high").create_messages(b"fLaCxxxx", 0.0, mime_type=mime)
    contents = _gemini_convert_messages_with_history(messages=messages[1:], model="gemini-4-argon")
    parts = contents[0]["parts"]
    assert parts[1]["inline_data"]["mime_type"] == mime


def test_completion_cost_known_for_gemini_models():
    from litellm import completion_cost

    from tests.conftest import fake_response

    for model in ("gemini/gemini-4-argon", "gemini/gemini-3.1-pro-preview"):
        response = fake_response("[00:01] A: hi")
        response.model = model
        assert completion_cost(completion_response=response) > 0


def test_effective_params_error_is_reported_not_raised():
    params = LLMClient("not-a-provider/xyz", "high").effective_request_params()
    assert "error" in params


SAFETY = [
    {"category": c, "threshold": "BLOCK_NONE"}
    for c in (
        "HARM_CATEGORY_HARASSMENT",
        "HARM_CATEGORY_HATE_SPEECH",
        "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "HARM_CATEGORY_DANGEROUS_CONTENT",
    )
]


@pytest.mark.parametrize("model", ["gemini/gemini-4-argon", "gemini/gemini-3.1-pro-preview", "gemini-2.5-flash", "vertex_ai/gemini-2.5-pro"])
def test_safety_settings_for_gemini(model):
    client = LLMClient(model, "low")
    assert client.request_params()["safety_settings"] == SAFETY
    assert client.effective_request_params()["safety_settings"] == SAFETY


@pytest.mark.parametrize("model", ["gpt-4o", "anthropic/claude-3-5-haiku-latest"])
def test_no_safety_settings_for_other_providers(model):
    assert "safety_settings" not in LLMClient(model, "low").request_params()


def test_safety_settings_reach_gemini_request_body():
    """litellm 1.109.1 turns the safety_settings kwarg into the request's safetySettings."""
    from litellm.llms.vertex_ai.gemini.transformation import _transform_request_body

    client = LLMClient("gemini/gemini-4-argon", "low")
    messages = client.create_messages(b"fLaCxxxx", 0.0)
    body = _transform_request_body(
        messages=messages,
        model="gemini-4-argon",
        optional_params=dict(client.effective_request_params()),
        custom_llm_provider="gemini",
        litellm_params={},
        cached_content=None,
    )
    assert body["safetySettings"] == SAFETY
    assert body["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "low"


def test_safety_settings_passed_to_completion(monkeypatch):
    from unittest.mock import MagicMock

    from src.llm_transcribe.models import ChunkData
    from tests.conftest import fake_response

    mock = MagicMock(return_value=fake_response("[00:01] A: hi"))
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion", mock)
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion_cost", lambda completion_response: 0.0)
    LLMClient("gemini/gemini-4-argon", "low").transcribe_chunk(
        ChunkData(chunk_index=0, start_time_seconds=0, end_time_seconds=60), b"a"
    )
    assert mock.call_args.kwargs["safety_settings"] == SAFETY


def test_defaults_are_argon_low():
    from src.llm_transcribe import defaults

    client = LLMClient()
    assert (client.model, client.reasoning_effort) == ("gemini/gemini-4-argon", "low")
    assert defaults.DEFAULT_CHUNK_DURATION_MINUTES == 10 and defaults.DEFAULT_OVERLAP_DURATION_MINUTES == 1
    params = client.effective_request_params()
    assert params["thinkingConfig"]["thinkingLevel"] == "low"
    assert params["max_output_tokens"] == 24576
    assert "temperature" not in params
    assert len(params["safety_settings"]) == 4


@pytest.mark.parametrize("model, expected", [
    ("gemini/gemini-4-argon", 65536),
    ("gemini/gemini-3.1-pro-preview", 65536),
    ("gemini-2.5-flash", 65535),  # vertex_ai limit in the model map
    ("gpt-4o", 16384),
    ("unknown-provider/xyz", 65536),
])
def test_max_tokens_clamped_to_model_limit(model, expected):
    assert LLMClient(model, "low", max_tokens=65536).request_params()["max_tokens"] == expected
