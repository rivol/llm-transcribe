"""Silence detection, silent chunks (not sent), and run-level problems / exit code 2."""

from unittest.mock import MagicMock

import pytest
from pydub import AudioSegment
from typer.testing import CliRunner

from src.llm_transcribe import cli
from src.llm_transcribe.audit import read_sidecar
from src.llm_transcribe.silence import SilenceMap, loudness_per_second
from tests.conftest import fake_response, speech_like

runner = CliRunner()


def noise_floor(ms, volume=-70.0):
    from pydub.generators import WhiteNoise

    return WhiteNoise(sample_rate=8000).to_audio_segment(duration=ms, volume=volume)


class TestSilenceMap:
    def test_loudness_per_second(self):
        audio = speech_like(3000) + AudioSegment.silent(2000, frame_rate=8000)
        levels = loudness_per_second(audio)
        assert len(levels) == 5
        assert all(-25 < lv < -15 for lv in levels[:3])
        assert levels[3:] == [None, None]

    def test_threshold_uses_floor_for_quiet_recordings(self):
        m = SilenceMap([-46.0] * 90 + [-58.0] * 10)
        assert m.threshold == -55.0
        assert m.sound_seconds(0, 100) == 90  # quiet laptop-mic speech is sound

    def test_threshold_relative_for_loud_recordings(self):
        m = SilenceMap([-16.0] * 90 + [-52.0] * 10)
        assert m.threshold == pytest.approx(-51.0)
        assert m.sound_seconds(90, 100) == 0  # room noise 36 dB below speech is silence

    def test_is_silent_needs_three_sound_seconds(self):
        m = SilenceMap([-20.0] * 50 + [None] * 60 + [-20.0, -20.0] + [None] * 10)
        assert m.is_silent(50, 122)
        assert not m.is_silent(40, 122)

    def test_lines_in_silence(self):
        m = SilenceMap([-20.0] * 100 + [None] * 60 + [-20.0] * 40)
        assert m.silent_stretches() == [(100, 160)]
        assert m.lines_in_silence([50, 101, 110, 150, 158, 170]) == [110, 150]

    def test_short_pauses_are_not_stretches(self):
        m = SilenceMap(([-20.0] * 30 + [None] * 19) * 4)
        assert m.silent_stretches() == []


@pytest.fixture
def mock_completion(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion", mock)
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion_cost", lambda completion_response: 0.1)
    return mock


def run(audio, temp_dir, *extra, chunk="1", overlap="0"):
    wav = temp_dir / "m.wav"
    audio.export(wav, format="wav")
    out = temp_dir / "m.txt"
    result = runner.invoke(cli.app, [str(wav), "-o", str(out), "-y", "--chunk-duration", chunk,
                                     "--overlap-duration", overlap, *extra])
    return result, out


class TestSilentChunks:
    def test_digital_silence_chunks_not_sent(self, temp_dir, mock_completion):
        """2.5 min of speech, then 2.5 min of digital silence."""
        audio = speech_like(150_000) + AudioSegment.silent(150_000, frame_rate=8000)
        mock_completion.side_effect = [
            fake_response("[00:05] A: one\n[00:50] B: two"),
            fake_response("[00:05] A: three\n[00:55] B: four"),
            fake_response("[00:05] A: five\n[00:25] B: six"),  # 120-180: speech until 150
        ]
        result, out = run(audio, temp_dir)
        assert result.exit_code == 0, result.output
        assert mock_completion.call_count == 3  # chunks 3 and 4 (180-300 s) are silent
        assert "2 silent" in result.stderr
        records = read_sidecar(temp_dir / "m.raw.jsonl")
        chunks = [r for r in records if r["type"] == "chunk"]
        assert [c["status"] for c in chunks] == ["ok", "ok", "ok", "silent", "silent"]
        assert chunks[3]["attempts"] == []
        assert records[0]["silence"]["threshold_dbfs"] < -30
        assert len(records[0]["loudness_dbfs"]) == 300
        assert records[-1]["chunks"]["silent"] == 2
        assert records[-1]["missing_ranges"] == []

    def test_room_noise_counts_as_silence(self, temp_dir, mock_completion):
        audio = speech_like(60_000) + noise_floor(120_000)
        mock_completion.return_value = fake_response("[00:05] A: one\n[00:50] B: two")
        result, _ = run(audio, temp_dir)
        assert result.exit_code == 0, result.output
        assert mock_completion.call_count == 1

    def test_quiet_speech_is_sent(self, temp_dir, mock_completion):
        audio = speech_like(60_000, volume=-48.0) + speech_like(60_000, volume=-48.0)
        mock_completion.return_value = fake_response("[00:05] A: one\n[00:50] B: two")
        result, _ = run(audio, temp_dir)
        assert mock_completion.call_count == 2

    def test_all_silent_exits_1_without_output(self, temp_dir, mock_completion):
        result, out = run(AudioSegment.silent(120_000, frame_rate=8000), temp_dir)
        assert result.exit_code == 1
        assert mock_completion.call_count == 0
        assert not out.exists()


class TestProblemsExitCode:
    def test_lines_in_silence_flagged(self, temp_dir, mock_completion):
        """The model invents lines for silent audio inside a chunk that also has speech."""
        audio = speech_like(30_000) + AudioSegment.silent(90_000, frame_rate=8000)
        mock_completion.return_value = fake_response(
            "[00:05] A: real\n[00:50] Carol: the weather is lovely today\n[01:30] Dave: welcome to Wednesday"
        )
        result, out = run(audio, temp_dir, chunk="2")
        assert result.exit_code == 2
        assert "lines_in_silence" in result.stderr
        assert "00:00:50" in result.stderr
        assert len(out.read_text().splitlines()) == 3  # flagged, not deleted
        summary = read_sidecar(temp_dir / "m.raw.jsonl")[-1]
        assert [p["code"] for p in summary["problems"]] == ["lines_in_silence"]

    def test_tail_gap_non_final_chunk(self, temp_dir, mock_completion):
        audio = speech_like(240_000)
        mock_completion.side_effect = [
            fake_response("[00:05] A: x\n[00:20] B: stopped early"),  # chunk 0-120: tail 100 s of speech
            fake_response("[00:05] A: y\n[01:50] B: z"),
        ]
        result, _ = run(audio, temp_dir, chunk="2")
        assert result.exit_code == 2
        assert "tail_gap chunk 0" in result.stderr

    def test_tail_gap_excused_when_tail_silent(self, temp_dir, mock_completion):
        audio = speech_like(25_000) + AudioSegment.silent(95_000, frame_rate=8000) + speech_like(120_000)
        mock_completion.side_effect = [
            fake_response("[00:05] A: x\n[00:20] B: then silence"),
            fake_response("[00:05] A: y\n[01:50] B: z"),
        ]
        result, _ = run(audio, temp_dir, chunk="2")
        assert result.exit_code == 0, result.stderr

    def test_tail_gap_in_final_chunk_ignored(self, temp_dir, mock_completion):
        mock_completion.return_value = fake_response("[00:05] A: x\n[00:10] B: y")
        result, _ = run(speech_like(240_000), temp_dir, chunk="4")
        assert result.exit_code == 0, result.stderr

    def test_partial_content_filter_exits_2(self, temp_dir, mock_completion):
        mock_completion.return_value = fake_response("[00:05] A: x\n[00:50] B: y", finish_reason="content_filter")
        result, _ = run(speech_like(60_000), temp_dir)
        assert mock_completion.call_count == 3
        assert result.exit_code == 2
        assert "chunk_degraded chunk 0: finish_reason=content_filter" in result.stderr

    def test_dropped_lines_exit_2(self, temp_dir, mock_completion):
        mock_completion.return_value = fake_response(
            "\n".join(["Intro one", "Intro two", "Intro three"] + [f"[00:{i:02d}] A: line {i}" for i in range(10, 50)])
        )
        result, _ = run(speech_like(60_000), temp_dir)
        assert result.exit_code == 2
        assert "lines_dropped" in result.stderr

    def test_clean_run_reports_no_problems(self, temp_dir, mock_completion):
        mock_completion.return_value = fake_response("[00:05] A: x\n[00:50] B: y")
        result, _ = run(speech_like(60_000), temp_dir)
        assert result.exit_code == 0
        assert "Problems: none" in result.stderr
