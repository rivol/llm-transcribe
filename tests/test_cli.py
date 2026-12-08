"""End-to-end CLI tests on a short silent WAV with completion() mocked."""

from unittest.mock import MagicMock

import pytest
from pydub import AudioSegment
from typer.testing import CliRunner

from src.llm_transcribe import cli
from tests.conftest import fake_response

runner = CliRunner()


@pytest.fixture
def wav(temp_dir):
    path = temp_dir / "meeting.wav"
    AudioSegment.silent(duration=150_000, frame_rate=8000).export(path, format="wav")
    return path


@pytest.fixture
def mock_completion(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion", mock)
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion_cost", lambda completion_response: 0.5)
    return mock


def run(wav, out, *extra):
    # 1-min chunks, no overlap: 150 s -> chunks 0-60, 60-120, 120-150
    args = [str(wav), "-o", str(out), "-y", "--chunk-duration", "1", "--overlap-duration", "0", *extra]
    return runner.invoke(cli.app, args)


def test_all_chunks_ok_exit_zero(wav, temp_dir, mock_completion):
    mock_completion.side_effect = [
        fake_response("[00:05] A: one\n[00:05] B: same second"),
        fake_response("[00:10] A: two"),
        fake_response("[00:10] B: three"),
    ]
    out = temp_dir / "meeting.txt"
    result = run(wav, out)
    assert result.exit_code == 0, result.output
    assert out.read_text().splitlines() == [
        "[00:00:05] A: one",
        "[00:00:05] B: same second",
        "[00:01:10] A: two",
        "[00:02:10] B: three",
    ]
    assert "completed successfully" in result.output
    assert "Total cost: $1.500000" in result.output


def test_failed_chunk_writes_output_and_exits_nonzero(wav, temp_dir, mock_completion):
    mock_completion.side_effect = [
        fake_response("[00:05] A: one"),
        RuntimeError("API down"),
        fake_response("[00:10] B: three"),
    ]
    out = temp_dir / "meeting.txt"
    result = run(wav, out)
    assert result.exit_code == cli.EXIT_INCOMPLETE == 2
    assert out.read_text().splitlines() == ["[00:00:05] A: one", "[00:02:10] B: three"]
    assert "completed successfully" not in result.output
    assert "00:01:00-00:02:00" in result.output


def test_truncated_last_chunk_exits_nonzero(wav, temp_dir, mock_completion):
    mock_completion.side_effect = [
        fake_response("[00:05] A: one"),
        fake_response("[00:10] A: two"),
        fake_response("[00:10] B: cut", finish_reason="length"),
    ]
    result = run(wav, temp_dir / "meeting.txt", "--chunk-retries", "0")
    assert result.exit_code == 2
    assert "00:02:10-00:02:30" in result.output


def test_retry_recovers_truncation_exit_zero(wav, temp_dir, mock_completion):
    mock_completion.side_effect = [
        fake_response("[00:05] A: one"),
        fake_response("[00:10] A: cut", finish_reason="length"),
        fake_response("[00:10] A: two\n[00:50] B: full"),
        fake_response("[00:10] B: three"),
    ]
    result = run(wav, temp_dir / "meeting.txt")
    assert result.exit_code == 0, result.output
    assert mock_completion.call_count == 4


def test_raw_sidecar_written(wav, temp_dir, mock_completion):
    from src.llm_transcribe.audit import read_sidecar

    mock_completion.side_effect = [
        fake_response("[00:05] A: one"),
        fake_response("[00:10] A: cut", finish_reason="length"),
        fake_response("[00:10] A: two"),
        fake_response("[00:10] B: three"),
    ]
    out = temp_dir / "meeting.transcript.txt"
    result = run(wav, out, "-m", "gemini/gemini-3.1-pro-preview", "--effort", "medium", "-c", "Alice and Bob")
    assert result.exit_code == 0, result.output

    records = read_sidecar(temp_dir / "meeting.transcript.raw.jsonl")
    assert [r["type"] for r in records][:4] == ["provenance", "chunk", "chunk", "chunk"]

    prov = records[0]
    assert prov["model"] == "gemini/gemini-3.1-pro-preview"
    assert prov["effort"] == "medium"
    assert prov["litellm_version"]
    assert len(prov["prompt_sha256"]) == 64
    assert {k: v for k, v in prov["request_params"].items() if k != "safety_settings"} == {
        "max_tokens": 65536, "reasoning_effort": "medium"
    }
    assert prov["safety_settings"] == prov["request_params"]["safety_settings"]
    assert {s["threshold"] for s in prov["safety_settings"]} == {"BLOCK_NONE"}
    assert prov["effective_params"]["safety_settings"] == prov["safety_settings"]
    assert "thinkingConfig" in prov["effective_params"]
    assert prov["meeting_context"] == "Alice and Bob"
    assert prov["chunks"] == 3
    assert "tool_git_sha" in prov
    assert prov["timeout_seconds"] == 900

    c0, c1 = records[1], records[2]
    assert (c0["chunk_index"], c0["start_seconds"], c0["end_seconds"]) == (0, 0.0, 60.0)
    assert c0["raw_text"] == "[00:05] A: one"
    assert c0["finish_reason"] == "stop"
    assert c0["usage"]["prompt_tokens"] == 1000
    assert c0["parse_stats"]["parsed"] == 1
    assert c0["context_sent"] is None
    assert c1["selected_attempt"] == 2
    assert [a["finish_reason"] for a in c1["attempts"]] == ["length", "stop"]
    assert c1["attempts"][0]["raw_response"] == "[00:10] A: cut"
    assert c1["context_sent"] is None  # no line of chunk 0 inside chunk 1 (no overlap)


def test_json_export_includes_raw_response(wav, temp_dir, mock_completion):
    import json

    mock_completion.side_effect = [fake_response("[00:05] A: one"), fake_response("[00:10] A: two"), fake_response("[00:10] B: three")]
    out = temp_dir / "meeting.txt"
    result = run(wav, out, "--export", "txt,json")
    assert result.exit_code == 0, result.output
    data = json.loads((temp_dir / "meeting.json").read_text())
    assert data["results"][0]["raw_response"] == "[00:05] A: one"
    assert data["results"][0]["status"] == "ok"


def test_end_of_run_summary_on_stderr_and_sidecar(wav, temp_dir, mock_completion):
    from src.llm_transcribe.audit import read_sidecar

    mock_completion.side_effect = [
        # 8 strict + 1 salvaged + 1 continuation = 10% unparsed: accepted without retry
        fake_response("\n".join(f"[00:0{i}] A: line {i}" for i in range(8)) + "\n[00:09: B: garbled bracket\ncontinued"),
        RuntimeError("API down"),
        fake_response("[00:10] B: three", finish_reason="length"),
        fake_response("[00:10] B: three"),
    ]
    out = temp_dir / "meeting.txt"
    result = run(wav, out)
    assert result.exit_code == 2

    stderr = result.stderr
    assert "Summary: 3 chunks (2 ok, 1 failed); 1 retried, 1 failed" in stderr
    assert "Lines: 9 parsed, 1 salvaged (0 bad timestamps), 1 continuation, 0 dropped; 10 written" in stderr
    assert "Missing time ranges (failed or truncated chunks): 00:01:00-00:02:00" in stderr
    assert "Total cost: $1.500000" in stderr
    assert "Total requests: 3" in stderr

    summary = read_sidecar(temp_dir / "meeting.raw.jsonl")[-1]
    assert summary["type"] == "summary"
    assert summary["exit_code"] == 2
    assert summary["missing_ranges"] == ["00:01:00-00:02:00"]
    assert summary["chunks"]["failed"] == 1
    assert summary["lines"]["written"] == 10


def test_overlap_context_echo_end_to_end(temp_dir, mock_completion):
    """2-min chunks with 1-min overlap: context is sent relative, echoed, and removed once."""
    wav = temp_dir / "m.wav"
    AudioSegment.silent(duration=210_000, frame_rate=8000).export(wav, format="wav")
    mock_completion.side_effect = [
        # chunk 0: 0-120 s
        fake_response("[00:10] A: hello\n[01:10] B: in the overlap\n[01:50] A: Yeah, that"),
        # chunk 1: 60-180 s; echoes context (relative to 60 s), then same-second new line
        fake_response(
            "[00:10] B: in the overlap\n[00:50] A: Yeah, that\n[00:50] B: when I check the logs\n[01:45] A: later"
        ),
        # chunk 2: 120-210 s; echo with drifted time and punctuation change
        fake_response("[00:46] A: later.\n[01:20] B: bye"),
    ]
    out = temp_dir / "m.txt"
    result = runner.invoke(cli.app, [str(wav), "-o", str(out), "-y", "--chunk-duration", "2", "--overlap-duration", "1"])
    assert result.exit_code == 0, result.output

    prompt1 = mock_completion.call_args_list[1].kwargs["messages"][1]["content"][0]["text"]
    assert "[00:10] B: in the overlap\n[00:50] A: Yeah, that" in prompt1
    prompt2 = mock_completion.call_args_list[2].kwargs["messages"][1]["content"][0]["text"]
    assert "[00:45] A: later" in prompt2

    assert out.read_text().splitlines() == [
        "[00:00:10] A: hello",
        "[00:01:10] B: in the overlap",
        "[00:01:50] A: Yeah, that",
        "[00:01:50] B: when I check the logs",
        "[00:02:45] A: later",
        "[00:03:20] B: bye",
    ]


def test_chunks_uploaded_as_flac_by_default(wav, temp_dir, mock_completion):
    import base64

    from src.llm_transcribe.audit import read_sidecar

    mock_completion.side_effect = [fake_response("[00:05] A: one"), fake_response("[00:10] A: two"), fake_response("[00:10] B: three")]
    result = run(wav, temp_dir / "meeting.txt")
    assert result.exit_code == 0, result.output
    file_data = mock_completion.call_args_list[0].kwargs["messages"][1]["content"][1]["file"]["file_data"]
    assert file_data.startswith("data:audio/flac;base64,")
    assert base64.b64decode(file_data.split(",", 1)[1])[:4] == b"fLaC"
    records = read_sidecar(temp_dir / "meeting.raw.jsonl")
    assert records[0]["upload_format"] == "flac"
    assert records[1]["upload_mime_type"] == "audio/flac"
    assert records[1]["upload_bytes"] > 0


def test_upload_format_wav_option(wav, temp_dir, mock_completion):
    mock_completion.side_effect = [fake_response("[00:05] A: one"), fake_response("[00:10] A: two"), fake_response("[00:10] B: three")]
    result = run(wav, temp_dir / "meeting.txt", "--upload-format", "wav")
    assert result.exit_code == 0, result.output
    file_data = mock_completion.call_args_list[0].kwargs["messages"][1]["content"][1]["file"]["file_data"]
    assert file_data.startswith("data:audio/wav;base64,")


def test_upload_format_invalid_exits_1(wav, temp_dir, mock_completion):
    result = run(wav, temp_dir / "meeting.txt", "--upload-format", "mp3")
    assert result.exit_code == 1
    assert mock_completion.call_count == 0
