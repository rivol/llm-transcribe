"""Tests for encoding chunks for upload (FLAC by default)."""

import io

import pytest
from pydub import AudioSegment

from src.llm_transcribe.audio import AudioProcessor
from src.llm_transcribe.models import ChunkData, Config


def chunk_of(segment):
    return ChunkData(chunk_index=0, start_time_seconds=0, end_time_seconds=len(segment) / 1000, audio_segment=segment)


def decode(data, fmt):
    return AudioSegment.from_file(io.BytesIO(data), format=fmt)


def test_default_upload_format_is_flac():
    assert Config().upload_format == "flac"


def test_flac_downmixed_and_resampled_to_16k():
    seg = AudioSegment.silent(duration=5000, frame_rate=48000).set_channels(2)
    data, mime = AudioProcessor(Config()).export_chunk_for_upload(chunk_of(seg))
    assert mime == "audio/flac"
    assert data[:4] == b"fLaC"
    out = decode(data, "flac")
    assert (out.channels, out.frame_rate, out.sample_width) == (1, 16000, 2)
    assert abs(len(out) - 5000) < 50


def test_flac_keeps_lower_sample_rate():
    seg = AudioSegment.silent(duration=2000, frame_rate=8000)
    data, _ = AudioProcessor(Config()).export_chunk_for_upload(chunk_of(seg))
    assert decode(data, "flac").frame_rate == 8000


def test_flac_much_smaller_than_wav():
    seg = AudioSegment.silent(duration=10000, frame_rate=48000).set_channels(2)
    proc = AudioProcessor(Config())
    flac, _ = proc.export_chunk_for_upload(chunk_of(seg), "flac")
    wav, mime = proc.export_chunk_for_upload(chunk_of(seg), "wav")
    assert mime == "audio/wav"
    assert wav[:4] == b"RIFF"
    assert len(flac) * 10 < len(wav)


def test_wav_option_unchanged():
    seg = AudioSegment.silent(duration=1000, frame_rate=44100).set_channels(2)
    data, _ = AudioProcessor(Config(upload_format="wav")).export_chunk_for_upload(chunk_of(seg))
    out = decode(data, "wav")
    assert (out.channels, out.frame_rate) == (2, 44100)


def test_invalid_upload_format_rejected():
    with pytest.raises(ValueError):
        Config(upload_format="mp3")


def test_flac_resampled_by_ffmpeg(monkeypatch):
    calls = []
    original = AudioSegment.export

    def spy(self, *args, **kwargs):
        calls.append(kwargs.get("parameters"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(AudioSegment, "export", spy)
    seg = AudioSegment.silent(duration=1000, frame_rate=44100).set_channels(2)
    AudioProcessor(Config()).export_chunk_for_upload(chunk_of(seg))
    assert calls == [["-ac", "1", "-ar", "16000", "-sample_fmt", "s16"]]


def test_tone_survives_resampling():
    from tests.conftest import speech_like

    seg = speech_like(3000, frame_rate=48000)
    data, _ = AudioProcessor(Config()).export_chunk_for_upload(chunk_of(seg))
    out = decode(data, "flac")
    assert out.frame_rate == 16000
    assert abs(out.dBFS - seg.dBFS) < 1.0


def _noise(ms, rate):
    from pydub.generators import WhiteNoise

    return WhiteNoise(sample_rate=rate).to_audio_segment(duration=ms, volume=-20)


def test_oversized_upload_falls_back_to_8k(monkeypatch):
    from src.llm_transcribe import defaults
    from src.llm_transcribe.audio import base64_size

    seg = _noise(4000, 48000)
    proc = AudioProcessor(Config())
    full, _ = proc.export_chunk_for_upload(chunk_of(seg))
    monkeypatch.setattr(defaults, "MAX_INLINE_UPLOAD_BYTES", base64_size(full) - 1)
    data, mime = proc.export_chunk_for_upload(chunk_of(seg))
    assert mime == "audio/flac"
    assert decode(data, "flac").frame_rate == 8000


def test_wav_too_large_falls_back_to_flac(monkeypatch):
    from src.llm_transcribe import defaults

    seg = _noise(4000, 48000)
    monkeypatch.setattr(defaults, "MAX_INLINE_UPLOAD_BYTES", 300_000)
    data, mime = AudioProcessor(Config(upload_format="wav")).export_chunk_for_upload(chunk_of(seg))
    assert mime == "audio/flac"


def test_upload_too_large_raises_with_hint(monkeypatch):
    from src.llm_transcribe import defaults
    from src.llm_transcribe.audio import UploadTooLargeError

    monkeypatch.setattr(defaults, "MAX_INLINE_UPLOAD_BYTES", 1000)
    with pytest.raises(UploadTooLargeError, match="--chunk-duration"):
        AudioProcessor(Config()).export_chunk_for_upload(chunk_of(_noise(4000, 48000)))


def test_upload_too_large_fails_chunk_not_run(monkeypatch, temp_dir):
    from unittest.mock import MagicMock

    from typer.testing import CliRunner

    from src.llm_transcribe import cli, defaults
    from tests.conftest import fake_response

    monkeypatch.setattr(defaults, "MAX_INLINE_UPLOAD_BYTES", 1000)
    mock = MagicMock(return_value=fake_response("[00:01] A: x"))
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion", mock)
    wav = temp_dir / "n.wav"
    _noise(60_000, 8000).export(wav, format="wav")
    result = CliRunner().invoke(cli.app, [str(wav), "-o", str(temp_dir / "n.txt"), "-y"])
    assert result.exit_code == 1  # the only chunk failed: nothing written
    assert mock.call_count == 0
    assert "smaller --chunk-duration" in result.stderr
