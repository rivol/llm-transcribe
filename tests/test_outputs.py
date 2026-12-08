"""Output safety: no output on total failure, atomic replace with .bak, overwrite refusal (exit 3)."""

from unittest.mock import MagicMock

import litellm
import pytest
from typer.testing import CliRunner

from src.llm_transcribe import cli
from tests.conftest import fake_response, speech_like

runner = CliRunner()


@pytest.fixture
def wav(temp_dir):
    path = temp_dir / "m.wav"
    speech_like(120_000).export(path, format="wav")
    return path


@pytest.fixture
def mock_completion(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion", mock)
    monkeypatch.setattr("src.llm_transcribe.llm_client.completion_cost", lambda completion_response: 0.1)
    return mock


def run(wav, out, *extra):
    return runner.invoke(cli.app, [str(wav), "-o", str(out), "--chunk-duration", "1", "--overlap-duration", "0", *extra])


OK = [fake_response("[00:05] A: new one"), fake_response("[00:05] B: new two")]


class TestNoUsableOutput:
    def test_auth_error_exits_1_and_writes_nothing(self, wav, temp_dir, mock_completion):
        mock_completion.side_effect = litellm.AuthenticationError("API key not valid", llm_provider="gemini", model="m")
        out = temp_dir / "m.txt"
        result = run(wav, out, "-y")
        assert result.exit_code == 1
        assert mock_completion.call_count == 2  # fail fast: one call per chunk
        assert not out.exists()
        assert "No transcript written" in result.stderr

    def test_auth_error_keeps_existing_transcript(self, wav, temp_dir, mock_completion):
        mock_completion.side_effect = litellm.AuthenticationError("bad key", llm_provider="gemini", model="m")
        out = temp_dir / "m.txt"
        out.write_text("[00:00:01] A: the good old transcript")
        result = run(wav, out, "-y")
        assert result.exit_code == 1
        assert out.read_text() == "[00:00:01] A: the good old transcript"
        assert not (temp_dir / "m.txt.bak").exists()


class TestReplace:
    def test_replacing_keeps_bak(self, wav, temp_dir, mock_completion):
        mock_completion.side_effect = OK
        out = temp_dir / "m.txt"
        out.write_text("old transcript")
        (temp_dir / "m.raw.jsonl").write_text('{"type": "provenance"}\n')
        result = run(wav, out, "-y")
        assert result.exit_code == 0, result.output
        assert out.read_text().startswith("[00:00:05] A: new one")
        assert (temp_dir / "m.txt.bak").read_text() == "old transcript"
        assert (temp_dir / "m.raw.jsonl.bak").read_text() == '{"type": "provenance"}\n'
        assert not list(temp_dir.glob(".m.txt.tmp-*"))


class TestOverwriteRefusal:
    def test_non_tty_without_yes_exits_3(self, wav, temp_dir, mock_completion):
        out = temp_dir / "m.txt"
        out.write_text("keep me")
        result = run(wav, out)
        assert result.exit_code == cli.EXIT_REFUSED == 3
        assert "Refusing to overwrite" in result.stderr
        assert mock_completion.call_count == 0
        assert out.read_text() == "keep me"

    def test_interactive_decline_exits_3(self, wav, temp_dir, mock_completion, monkeypatch):
        monkeypatch.setattr(cli, "_stdin_is_tty", lambda: True)
        monkeypatch.setattr(cli.Confirm, "ask", lambda *a, **k: False)
        out = temp_dir / "m.txt"
        out.write_text("keep me")
        result = run(wav, out)
        assert result.exit_code == 3
        assert "Aborted" in result.output
        assert out.read_text() == "keep me"

    def test_interactive_eof_exits_3(self, wav, temp_dir, mock_completion, monkeypatch):
        def eof(*a, **k):
            raise EOFError

        monkeypatch.setattr(cli, "_stdin_is_tty", lambda: True)
        monkeypatch.setattr(cli.Confirm, "ask", eof)
        out = temp_dir / "m.txt"
        out.write_text("keep me")
        assert run(wav, out).exit_code == 3

    def test_interactive_confirm_overwrites(self, wav, temp_dir, mock_completion, monkeypatch):
        monkeypatch.setattr(cli, "_stdin_is_tty", lambda: True)
        monkeypatch.setattr(cli.Confirm, "ask", lambda *a, **k: True)
        mock_completion.side_effect = OK
        out = temp_dir / "m.txt"
        out.write_text("old")
        assert run(wav, out).exit_code == 0
        assert (temp_dir / "m.txt.bak").read_text() == "old"
