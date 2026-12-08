"""--from-sidecar (rebuild without API calls) and --resume (reuse finished chunks)."""

import json
from unittest.mock import MagicMock

import litellm
import pytest
from typer.testing import CliRunner

from src.llm_transcribe import cli
from src.llm_transcribe.audit import read_sidecar
from tests.conftest import fake_response, speech_like

runner = CliRunner()


@pytest.fixture
def wav(temp_dir):
    path = temp_dir / "m.wav"
    speech_like(180_000).export(path, format="wav")
    return path


@pytest.fixture
def mock_completion(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion", mock)
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion_cost", lambda completion_response: 0.1)
    return mock


def run(*args):
    return runner.invoke(cli.app, [*map(str, args)])


def transcribe(wav, out, *extra):
    return run(wav, "-o", out, "--chunk-duration", "1", "--overlap-duration", "0", *extra)


RESPONSES = [
    fake_response("[00:05] A: one\n[00:05] B: same second"),
    fake_response("[00:10] A: two"),
    fake_response("[00:10] B: three"),
]
EXPECTED = ["[00:00:05] A: one", "[00:00:05] B: same second", "[00:01:10] A: two", "[00:02:10] B: three"]


class TestFromSidecar:
    def test_rebuild_matches_original_without_api_calls(self, wav, temp_dir, mock_completion):
        mock_completion.side_effect = list(RESPONSES)
        out = temp_dir / "m.txt"
        assert transcribe(wav, out, "-y").exit_code == 0
        calls = mock_completion.call_count
        rebuilt = temp_dir / "rebuilt.txt"
        result = run("--from-sidecar", temp_dir / "m.raw.jsonl", "-o", rebuilt)
        assert result.exit_code == 0, result.output
        assert mock_completion.call_count == calls
        assert rebuilt.read_text() == out.read_text()
        assert rebuilt.read_text().splitlines() == EXPECTED
        assert "Total cost: $0.300000" in result.stderr

    def test_default_output_name_and_overwrite_refusal(self, wav, temp_dir, mock_completion):
        mock_completion.side_effect = list(RESPONSES)
        out = temp_dir / "m.txt"
        transcribe(wav, out, "-y")
        result = run("--from-sidecar", temp_dir / "m.raw.jsonl")  # -> m.txt, exists, no -y
        assert result.exit_code == 3
        result = run("--from-sidecar", temp_dir / "m.raw.jsonl", "-y")
        assert result.exit_code == 0
        assert (temp_dir / "m.txt.bak").exists()

    def test_killed_run_sidecar(self, wav, temp_dir, mock_completion):
        mock_completion.side_effect = list(RESPONSES)
        transcribe(wav, temp_dir / "m.txt", "-y")
        sidecar = temp_dir / "m.raw.jsonl"
        lines = sidecar.read_text().splitlines()
        # provenance + chunk 0 + half-written chunk 1 record (process killed)
        killed = temp_dir / "killed.raw.jsonl"
        killed.write_text("\n".join(lines[:2] + [lines[2][: len(lines[2]) // 2]]) + "\n")
        result = run("--from-sidecar", killed)
        assert result.exit_code == 2
        assert (temp_dir / "killed.txt").read_text().splitlines() == EXPECTED[:2]
        assert "missing_audio: 00:01:00-00:03:00" in result.stderr

    def test_not_a_sidecar(self, temp_dir):
        bad = temp_dir / "x.raw.jsonl"
        bad.write_text(json.dumps({"type": "chunk"}) + "\n")
        assert run("--from-sidecar", bad).exit_code == 1


class TestResume:
    def _first_run_with_failed_chunk(self, wav, out, mock_completion):
        timeout = litellm.Timeout("timed out", model="m", llm_provider="gemini")
        mock_completion.side_effect = [RESPONSES[0], timeout, timeout, timeout, RESPONSES[2]]
        result = transcribe(wav, out, "-y")
        assert result.exit_code == 2
        mock_completion.reset_mock()

    def test_resume_only_calls_missing_chunks(self, wav, temp_dir, mock_completion):
        out = temp_dir / "m.txt"
        self._first_run_with_failed_chunk(wav, out, mock_completion)
        mock_completion.side_effect = [RESPONSES[1]]
        result = transcribe(wav, out, "--resume")  # implies -y
        assert result.exit_code == 0, result.output
        assert mock_completion.call_count == 1
        assert out.read_text().splitlines() == EXPECTED
        records = read_sidecar(temp_dir / "m.raw.jsonl")
        assert records[0]["resumed_from"]["reused_chunks"] == [0, 2]
        assert [r["reused"] for r in records if r["type"] == "chunk"] == [True, False, True]
        assert (temp_dir / "m.raw.jsonl.bak").exists()
        assert "Total cost: $0.100000" in result.stderr  # only the new call

    def test_resume_refuses_different_params(self, wav, temp_dir, mock_completion):
        out = temp_dir / "m.txt"
        self._first_run_with_failed_chunk(wav, out, mock_completion)
        result = transcribe(wav, out, "--resume", "--effort", "high")
        assert result.exit_code == 1
        assert "Cannot resume" in result.output and "effort" in result.output
        assert mock_completion.call_count == 0

    def test_resume_without_sidecar_runs_everything(self, wav, temp_dir, mock_completion):
        mock_completion.side_effect = list(RESPONSES)
        result = transcribe(wav, temp_dir / "m.txt", "--resume")
        assert result.exit_code == 0
        assert mock_completion.call_count == 3
