"""Pytest configuration and fixtures."""

import os

# Use litellm's bundled model/price map instead of fetching it from GitHub at import
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import pytest
from pathlib import Path
import tempfile
import os

from src.llm_transcribe.models import Config, ChunkData, TranscriptionLine, TranscriptionResult


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_config():
    """Create a sample configuration for testing."""
    return Config(
        chunk_duration_minutes=10,
        overlap_duration_minutes=1,
        model="gpt-4o-mini",
        temperature=0.0,
        max_tokens=2000,
        verbose=False
    )


@pytest.fixture
def sample_chunks():
    """Create sample chunk data for testing."""
    return [
        ChunkData(
            chunk_index=0,
            start_time_seconds=0.0,
            end_time_seconds=600.0,  # 10 minutes
            audio_segment=None
        ),
        ChunkData(
            chunk_index=1,
            start_time_seconds=540.0,  # 9 minutes (1 minute overlap)
            end_time_seconds=1140.0,  # 19 minutes
            audio_segment=None
        ),
        ChunkData(
            chunk_index=2,
            start_time_seconds=1080.0,  # 18 minutes (1 minute overlap)
            end_time_seconds=1680.0,  # 28 minutes
            audio_segment=None
        )
    ]


@pytest.fixture
def sample_transcription_lines():
    """Create sample transcription lines for testing."""
    return [
        TranscriptionLine(timestamp=30.0, speaker="Alice", text="Hello everyone"),
        TranscriptionLine(timestamp=65.0, speaker="Bob", text="Hi there"),
        TranscriptionLine(timestamp=120.0, speaker="Alice", text="How are you doing?"),
        TranscriptionLine(timestamp=180.0, speaker="Charlie", text="I'm doing well, thanks")
    ]


@pytest.fixture
def sample_transcription_result():
    """Create a sample transcription result for testing."""
    lines = [
        TranscriptionLine(timestamp=30.0, speaker="Alice", text="Hello everyone"),
        TranscriptionLine(timestamp=65.0, speaker="Bob", text="Hi there"),
        TranscriptionLine(timestamp=120.0, speaker="Alice", text="How are you doing?")
    ]
    
    return TranscriptionResult(
        chunk_index=0,
        lines=lines,
        raw_response="[00:00:30] Alice: Hello everyone\n[00:01:05] Bob: Hi there\n[00:02:00] Alice: How are you doing?",
        model_used="gpt-4o-mini",
        processing_time_seconds=2.5
    )

@pytest.fixture(autouse=True)
def no_real_llm_calls(monkeypatch):
    """Guard: tests must never reach a real LLM API.

    Drops API keys from the environment, replaces litellm.completion in llm_client with a
    function that fails loudly unless a test patches it, and skips retry backoff sleeps
    (recorded in the returned list instead).
    """
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "VERTEXAI_PROJECT"):
        monkeypatch.delenv(var, raising=False)

    def _forbidden(*args, **kwargs):
        raise RuntimeError("Real LLM call attempted in a test; patch llm_client.completion")

    monkeypatch.setattr("src.llm_transcribe.llm_client.completion", _forbidden)
    sleeps = []
    monkeypatch.setattr("src.llm_transcribe.llm_client._sleep", sleeps.append)
    return sleeps


def fake_response(text, finish_reason="stop", prompt_tokens=1000, completion_tokens=500, reasoning_tokens=200):
    """A litellm ModelResponse like Gemini returns, for mocking completion()."""
    import litellm

    return litellm.ModelResponse(
        choices=[{"message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}],
        usage={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
        model="gemini-3.1-pro-preview",
    )


def speech_like(duration_ms, frame_rate=8000, volume=-20.0):
    """A tone at speech level (silent audio is no longer sent to the model)."""
    from pydub.generators import Sine

    return Sine(220, sample_rate=frame_rate).to_audio_segment(duration=duration_ms, volume=volume)
