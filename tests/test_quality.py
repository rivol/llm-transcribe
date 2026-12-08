"""Tests for repetition / giant-line detection and attempt ranking."""

from unittest.mock import MagicMock

import pytest

from src.llm_transcribe.llm_client import LLMClient
from src.llm_transcribe.models import ChunkData, TranscriptionLine
from src.llm_transcribe.quality import find_long_lines, find_repetition
from tests.conftest import fake_response


def L(ts, speaker, text):
    return TranscriptionLine(timestamp=ts, speaker=speaker, text=text)


class TestRepetition:
    def test_three_identical_lines_same_speaker(self):
        lines = [L(i, "A", "I think we should do that") for i in range(3)]
        assert "3 repeated lines" in find_repetition(lines)

    def test_near_identical_lines(self):
        lines = [L(0, "A", "we should ship the release today"), L(5, "A", "we should ship the release today."),
                 L(9, "A", "We should ship the release today")]
        assert find_repetition(lines)

    def test_two_identical_ok(self):
        assert find_repetition([L(0, "A", "Seda küll."), L(1, "A", "Seda küll.")]) is None

    def test_short_backchannels_need_five(self):
        assert find_repetition([L(i, "A", "Yeah.") for i in range(4)]) is None
        assert find_repetition([L(i, "A", "Yeah.") for i in range(5)])

    def test_different_speakers_not_a_loop(self):
        assert find_repetition([L(i, s, "Have a nice day.") for i, s in enumerate("ABCD")]) is None

    def test_ngram_loop_within_line(self):
        text = "and then we go " * 6
        assert "x6" in find_repetition([L(0, "A", text)])

    def test_normal_long_line_ok(self):
        text = " ".join(f"word{i}" for i in range(120))
        assert find_repetition([L(0, "A", text)]) is None


class TestLongLines:
    def test_over_150_words_flagged(self):
        assert find_long_lines([L(1485, "A", "w " * 151)]) == ["00:24:45 (151 words)"]

    def test_110_words_normal(self):
        assert find_long_lines([L(0, "A", "w " * 110)]) == []


@pytest.fixture
def mock_completion(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion", mock)
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion_cost", lambda completion_response: 0.01)
    return mock


CHUNK = ChunkData(chunk_index=0, start_time_seconds=0, end_time_seconds=600)
LOOP = "\n".join(["[00:01] A: hello there"] + [f"[00:{i:02d}] B: and so on and so forth" for i in range(2, 40)])
CLEAN = "[00:01] A: hello there\n[09:40] B: bye"


class TestAttemptSelection:
    def test_repetition_triggers_retry(self, mock_completion):
        mock_completion.side_effect = [fake_response(LOOP), fake_response(CLEAN)]
        result = LLMClient().transcribe_chunk(CHUNK, b"a")
        assert mock_completion.call_count == 2
        assert result.attempts[0].problems[0].startswith("repetition")
        assert result.status == "ok"

    def test_looping_attempt_with_more_lines_not_preferred(self, mock_completion):
        truncated = "[00:01] A: hello there\n[04:00] B: cut here"
        mock_completion.side_effect = [fake_response(LOOP), fake_response(truncated, finish_reason="length"), fake_response(LOOP)]
        result = LLMClient().transcribe_chunk(CHUNK, b"a")
        assert result.selected_attempt == 2
        assert result.status == "truncated"

    def test_persistent_long_line_degraded(self, mock_completion):
        giant = "[00:01] A: " + " ".join(f"w{i}" for i in range(200))
        mock_completion.return_value = fake_response(giant)
        result = LLMClient().transcribe_chunk(CHUNK, b"a")
        assert mock_completion.call_count == 3
        assert result.status == "degraded"
        assert result.problems[0].startswith("long lines")
