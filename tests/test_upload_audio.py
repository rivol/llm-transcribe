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
