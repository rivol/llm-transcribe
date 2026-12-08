"""Tests for truncation detection, chunk retries and missing-range reporting (mocked completion)."""

import logging
from unittest.mock import MagicMock

import httpx
import litellm
import pytest

from src.llm_transcribe import defaults
from src.llm_transcribe.llm_client import LLMClient
from src.llm_transcribe.models import ChunkData, Config, TranscriptionJob, TranscriptionLine, TranscriptionResult
from tests.conftest import fake_response

CLEAN = "[00:05] A: hello\n[09:30] B: near the end"


@pytest.fixture
def mock_completion(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion", mock)
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion_cost", lambda completion_response: 0.01)
    return mock


def chunk(idx=0, start=0.0, end=600.0):
    return ChunkData(chunk_index=idx, start_time_seconds=start, end_time_seconds=end)


class TestRequestParams:
    def test_defaults_passed_to_completion(self, mock_completion):
        mock_completion.return_value = fake_response(CLEAN)
        LLMClient("gemini/x", "medium").transcribe_chunk(chunk(), b"a")
        kwargs = mock_completion.call_args.kwargs
        assert kwargs["max_tokens"] == defaults.DEFAULT_MAX_TOKENS == 24576
        assert "temperature" not in kwargs  # not sent by default
        assert kwargs["reasoning_effort"] == "medium"
        assert kwargs["model"] == "gemini/x"

    def test_temperature_dropped_for_gemini_4(self, mock_completion):
        mock_completion.return_value = fake_response(CLEAN)
        LLMClient("gemini/gemini-4-argon", "low", temperature=0.1).transcribe_chunk(chunk(), b"a")
        assert "temperature" not in mock_completion.call_args.kwargs

    def test_temperature_sent_for_gemini_3(self, mock_completion):
        mock_completion.return_value = fake_response(CLEAN)
        LLMClient("gemini/gemini-3.1-pro-preview", "medium", temperature=0.1).transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_args.kwargs["temperature"] == 0.1

    def test_overrides(self, mock_completion):
        mock_completion.return_value = fake_response(CLEAN)
        LLMClient("m", "low", max_tokens=1234, temperature=1.0).transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_args.kwargs["max_tokens"] == 1234
        assert mock_completion.call_args.kwargs["temperature"] == 1.0

    def test_audio_sent_as_file_data_uri(self, mock_completion):
        mock_completion.return_value = fake_response(CLEAN)
        LLMClient().transcribe_chunk(chunk(), b"RIFFdata")
        parts = mock_completion.call_args.kwargs["messages"][1]["content"]
        assert parts[1]["type"] == "file"
        assert parts[1]["file"]["file_data"].startswith("data:audio/wav;base64,")


class TestRetries:
    def test_clean_response_single_attempt(self, mock_completion):
        mock_completion.return_value = fake_response(CLEAN)
        client = LLMClient()
        result = client.transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_count == 1
        assert result.status == "ok"
        assert result.finish_reason == "stop"
        assert len(result.lines) == 2
        assert len(result.attempts) == 1
        assert result.attempts[0].usage["completion_tokens_details"]["reasoning_tokens"] == 200
        assert client.total_cost == pytest.approx(0.01)

    def test_truncated_then_clean(self, mock_completion):
        mock_completion.side_effect = [
            fake_response("[00:05] A: hello\n[03:00] B: cut", finish_reason="length"),
            fake_response(CLEAN),
        ]
        client = LLMClient()
        result = client.transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_count == 2
        assert result.status == "ok"
        assert [a.finish_reason for a in result.attempts] == ["length", "stop"]
        assert result.attempts[0].problems == ["truncated (finish_reason=length)"]
        assert result.lines[-1].text == "near the end"
        assert client.total_cost == pytest.approx(0.02)

    def test_always_truncated(self, mock_completion):
        mock_completion.return_value = fake_response("[00:05] A: hello\n[03:00] B: cut", finish_reason="length")
        result = LLMClient().transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_count == 1 + defaults.DEFAULT_CHUNK_RETRIES
        assert result.status == "truncated"
        assert result.lines[-1].timestamp == 180.0

    def test_unparsed_lines_trigger_retry(self, mock_completion):
        bad = "\n".join([f"[00:0{i}] A: line {i}" for i in range(8)] + ["[99:00] B: garbled", "[98:00] B: garbled"])
        mock_completion.side_effect = [fake_response(bad), fake_response(CLEAN)]
        result = LLMClient().transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_count == 2
        assert "20% unparsed lines" in result.attempts[0].problems
        assert result.status == "ok"

    def test_ten_percent_unparsed_is_accepted(self, mock_completion):
        text = "\n".join([f"[00:0{i}] A: line {i}" for i in range(9)] + ["[99:00] B: garbled"])
        mock_completion.return_value = fake_response(text)
        result = LLMClient().transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_count == 1
        assert result.status == "ok"

    def test_best_attempt_kept_when_all_bad(self, mock_completion):
        mock_completion.side_effect = [
            fake_response("[00:05] A: short", finish_reason="length"),
            fake_response("[00:05] A: a\n[01:00] B: b\n[02:00] A: c", finish_reason="length"),
            fake_response("prose without timestamps"),
        ]
        result = LLMClient().transcribe_chunk(chunk(), b"a")
        assert result.status == "truncated"
        assert len(result.lines) == 3
        assert len(result.attempts) == 3

    def test_no_retries_option(self, mock_completion):
        mock_completion.return_value = fake_response("[00:05] A: x", finish_reason="length")
        result = LLMClient(chunk_retries=0).transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_count == 1
        assert result.status == "truncated"

    def test_unknown_error_fails_fast(self, mock_completion, no_real_llm_calls):
        mock_completion.side_effect = RuntimeError("boom")
        result = LLMClient().transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_count == 1
        assert result.status == "failed"
        assert result.lines == []
        assert result.attempts[0].error == "RuntimeError: boom"
        assert result.attempts[0].retryable is False
        assert no_real_llm_calls == []

    @pytest.mark.parametrize("make_error", [
        lambda: litellm.AuthenticationError("bad key", llm_provider="gemini", model="m"),
        lambda: litellm.BadRequestError("bad request", model="m", llm_provider="gemini"),
        lambda: litellm.NotFoundError("no model", model="m", llm_provider="gemini"),
        lambda: litellm.PermissionDeniedError("denied", llm_provider="gemini", model="m", response=httpx.Response(403, request=httpx.Request("POST", "https://x"))),
    ])
    def test_non_retryable_api_errors_fail_fast(self, mock_completion, make_error):
        mock_completion.side_effect = make_error()
        result = LLMClient().transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_count == 1
        assert result.status == "failed"

    @pytest.mark.parametrize("make_error", [
        lambda: litellm.Timeout("Write timed out. Timeout passed=600.0", model="m", llm_provider="gemini"),
        lambda: litellm.APIConnectionError("conn reset", llm_provider="gemini", model="m"),
        lambda: litellm.RateLimitError("429", llm_provider="gemini", model="m"),
        lambda: litellm.ServiceUnavailableError("503", llm_provider="gemini", model="m"),
        lambda: litellm.InternalServerError("500", llm_provider="gemini", model="m"),
        lambda: litellm.APIError(502, "bad gateway", llm_provider="gemini", model="m"),
    ])
    def test_transient_errors_retried_with_backoff(self, mock_completion, no_real_llm_calls, make_error):
        mock_completion.side_effect = [make_error(), make_error(), fake_response(CLEAN)]
        result = LLMClient().transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_count == 3
        assert result.status == "ok"
        assert result.selected_attempt == 3
        assert all(a.retryable for a in result.attempts[:2])
        assert no_real_llm_calls == [15.0, 60.0]

    def test_transient_error_exhausts_budget(self, mock_completion, no_real_llm_calls):
        mock_completion.side_effect = litellm.Timeout("timed out", model="m", llm_provider="gemini")
        result = LLMClient().transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_count == 1 + defaults.DEFAULT_CHUNK_RETRIES
        assert result.status == "failed"
        assert [a.error.split(":")[0] for a in result.attempts] == ["Timeout"] * 3
        assert no_real_llm_calls == [15.0, 60.0]

    def test_empty_content_filter_response_retried(self, mock_completion, no_real_llm_calls):
        mock_completion.side_effect = [fake_response("", finish_reason="content_filter"), fake_response(CLEAN)]
        result = LLMClient().transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_count == 2
        assert result.status == "ok"
        first = result.attempts[0]
        assert first.finish_reason == "content_filter"
        assert first.cost == pytest.approx(0.01)
        assert first.usage["prompt_tokens"] == 1000
        assert "EmptyResponseError" in first.error

    def test_quality_retry_has_no_backoff(self, mock_completion, no_real_llm_calls):
        mock_completion.side_effect = [fake_response("[00:05] A: x", finish_reason="length"), fake_response(CLEAN)]
        LLMClient().transcribe_chunk(chunk(), b"a")
        assert no_real_llm_calls == []

    def test_other_finish_reason_degraded(self, mock_completion):
        mock_completion.return_value = fake_response(CLEAN, finish_reason="content_filter")
        result = LLMClient().transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_count == 3
        assert result.status == "degraded"

    def test_tail_gap_warns_without_retry(self, mock_completion, caplog):
        mock_completion.return_value = fake_response("[00:05] A: hello\n[05:00] B: then silence")
        with caplog.at_level(logging.WARNING):
            result = LLMClient().transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_count == 1
        assert result.status == "ok"
        assert any("before chunk end" in r.getMessage() for r in caplog.records)

    def test_cost_unknown_does_not_fail_chunk(self, monkeypatch, mock_completion):
        def raising_cost(completion_response):
            raise Exception("model not in price map")

        monkeypatch.setattr("src.llm_transcribe.llm_client.completion_cost", raising_cost)
        mock_completion.return_value = fake_response(CLEAN)
        result = LLMClient().transcribe_chunk(chunk(), b"a")
        assert result.status == "ok"
        assert result.attempts[0].cost is None


def _job(temp_dir, chunks, results):
    f = temp_dir / "in.wav"
    f.touch()
    return TranscriptionJob(
        input_file=f, output_file=temp_dir / "out.txt", model="m", config=Config(), chunks=chunks, results=results
    )


def _result(idx, status="ok", last_ts=None):
    lines = [] if status == "failed" else [TranscriptionLine(timestamp=last_ts or idx * 540 + 10, speaker="A", text="x")]
    return TranscriptionResult(
        chunk_index=idx, lines=lines, raw_response="", model_used="m", processing_time_seconds=0, status=status
    )


CHUNKS = [chunk(0, 0, 600), chunk(1, 540, 1140), chunk(2, 1080, 1500)]


class TestMissingRanges:
    def test_all_ok(self, temp_dir):
        job = _job(temp_dir, CHUNKS, [_result(0), _result(1), _result(2)])
        assert job.missing_ranges() == []

    def test_failed_middle_chunk(self, temp_dir):
        job = _job(temp_dir, CHUNKS, [_result(0), _result(1, "failed"), _result(2)])
        assert job.missing_ranges() == [(600.0, 1080.0)]

    def test_failed_last_chunk(self, temp_dir):
        job = _job(temp_dir, CHUNKS, [_result(0), _result(1), _result(2, "failed")])
        assert job.missing_ranges() == [(1140.0, 1500.0)]

    def test_truncated_last_chunk(self, temp_dir):
        job = _job(temp_dir, CHUNKS, [_result(0), _result(1), _result(2, "truncated", last_ts=1300)])
        assert job.missing_ranges() == [(1300.0, 1500.0)]

    def test_truncation_covered_by_next_chunk_overlap(self, temp_dir):
        job = _job(temp_dir, CHUNKS, [_result(0, "truncated", last_ts=570), _result(1), _result(2)])
        assert job.missing_ranges() == []

    def test_missing_result(self, temp_dir):
        job = _job(temp_dir, CHUNKS, [_result(0), _result(1)])
        assert job.missing_ranges() == [(1140.0, 1500.0)]


class TestTimeout:
    def test_default_timeout_passed(self, mock_completion):
        mock_completion.return_value = fake_response(CLEAN)
        LLMClient().transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_args.kwargs["timeout"] == defaults.DEFAULT_TIMEOUT_SECONDS >= 900

    def test_timeout_override(self, mock_completion):
        mock_completion.return_value = fake_response(CLEAN)
        LLMClient(timeout=1200).transcribe_chunk(chunk(), b"a")
        assert mock_completion.call_args.kwargs["timeout"] == 1200


class TestMissingRangesDegraded:
    def test_degraded_covers_only_to_last_timed_line(self, temp_dir):
        job = _job(temp_dir, CHUNKS, [_result(0), _result(1, "degraded", last_ts=700), _result(2)])
        assert job.missing_ranges() == [(700.0, 1080.0)]

    def test_degraded_with_only_guessed_times_covers_nothing(self, temp_dir):
        r1 = _result(1, "degraded", last_ts=540)
        r1.lines[0].timestamp_guessed = True
        job = _job(temp_dir, CHUNKS, [_result(0), r1, _result(2)])
        assert job.missing_ranges() == [(600.0, 1080.0)]

    def test_silent_chunk_counts_as_covered(self, temp_dir):
        r2 = TranscriptionResult(chunk_index=2, lines=[], raw_response="", model_used="m", processing_time_seconds=0, status="silent")
        job = _job(temp_dir, CHUNKS, [_result(0), _result(1), r2])
        assert job.missing_ranges() == []
