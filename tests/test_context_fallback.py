"""Tests for building the overlap context sent to the next chunk."""

from unittest.mock import MagicMock

from src.llm_transcribe.llm_client import LLMClient
from src.llm_transcribe.models import ChunkData, Config, TranscriptionLine, TranscriptionResult
from src.llm_transcribe.transcriber import TranscriptionEngine


def result(idx, lines):
    return TranscriptionResult(chunk_index=idx, lines=lines, raw_response="", model_used="m", processing_time_seconds=0)


def L(ts, speaker="A", text="x"):
    return TranscriptionLine(timestamp=ts, speaker=speaker, text=text)


class TestExtractContext:
    def test_only_overlap_lines(self):
        engine = TranscriptionEngine(Config())
        prev = result(0, [L(100), L(539, text="before"), L(540, text="at start"), L(590, text="late")])
        ctx = engine.extract_context(prev, 540.0)
        assert ctx == "[00:09:00] A: at start\n[00:09:50] A: late"

    def test_no_overlap_lines_means_no_context(self):
        """Truncated previous chunk: no 3-line fallback with clamped timestamps."""
        engine = TranscriptionEngine(Config())
        prev = result(0, [L(100), L(200), L(480)])
        assert engine.extract_context(prev, 540.0) == ""

    def test_default_uses_config_overlap(self):
        engine = TranscriptionEngine(Config(chunk_duration_minutes=10, overlap_duration_minutes=2))
        prev = result(0, [L(470), L(480, text="in overlap")])  # chunk 1 starts at 8:00
        assert engine.extract_context(prev) == "[00:08:00] A: in overlap"


class TestLastMinuteContextOverlap:
    def test_overlap_two_minutes(self):
        r = result(1, [L(900), L(959), L(960, text="ctx")])  # step 8 min -> chunk 2 starts at 16:00
        assert r.get_last_minute_context(10, 2) == "[00:16:00] A: ctx"


class TestRelativeContextNoClamping:
    def test_pre_start_lines_dropped_not_clamped(self):
        client = LLMClient()
        ctx = "[00:08:30] A: old\n[00:09:10] B: new"
        assert client._convert_context_to_relative(ctx, 540.0) == "[00:10] B: new"

    def test_all_pre_start_lines_sends_no_context_prompt(self):
        client = LLMClient()
        messages = client.create_messages(b"audio", 540.0, "[00:08:30] A: old\n[00:08:40] B: older")
        text = messages[1]["content"][0]["text"]
        assert "Context from previous chunk" not in text
        assert "[00:00]" not in text.replace("Start timestamps from [00:00]", "")


class TestProcessChunkContext:
    def _engine_with_mock(self):
        engine = TranscriptionEngine(Config())
        engine.audio_processor.export_chunk_for_upload = MagicMock(return_value=(b"audio", "audio/flac"))
        engine.llm_client.transcribe_chunk = MagicMock(return_value=result(1, []))
        return engine

    def _job(self, prev_lines):
        job = MagicMock()
        job.chunks = [
            ChunkData(chunk_index=0, start_time_seconds=0, end_time_seconds=600),
            ChunkData(chunk_index=1, start_time_seconds=540, end_time_seconds=1140),
        ]
        job.results = [result(0, prev_lines)]
        job.context = None
        job.silence_map = lambda: None
        return job

    def test_context_passed_from_overlap(self):
        engine = self._engine_with_mock()
        engine.process_chunk(self._job([L(100), L(560, text="ctx")]), 1)
        context = engine.llm_client.transcribe_chunk.call_args.args[2]
        assert context == "[00:09:20] A: ctx"

    def test_no_context_when_previous_truncated(self):
        engine = self._engine_with_mock()
        engine.process_chunk(self._job([L(100), L(300)]), 1)
        assert engine.llm_client.transcribe_chunk.call_args.args[2] is None
