"""Golden replay tests on synthetic sidecars.

Each case builds a sidecar shaped like the ones the tool writes (provenance + one record per
chunk with the raw model output of every attempt), replays it with --from-sidecar logic and
checks the merged transcript, the problems and the exit code. The cases mirror failure modes
seen in real runs:

- multi_chunk_echo: three chunks whose overlap context is echoed back with drifted times and
  changed punctuation; the echo must be removed exactly once.
- same_second_pairs: many backchannel + reply pairs in the same second; all must survive.
- failed_middle_chunk: the middle chunk timed out (no text) -> missing_audio + chunk_failed.
- content_filter: the middle chunk came back empty with finish_reason=content_filter -> same.
- giant_lines: two chunks with lines over 150 words -> degraded but covered, long_lines.
- single_chunk: one chunk with same-second and out-of-order lines -> kept as is, exit 0.
- silent_tail: the last chunk is digital silence but the model invented 9 lines for it
  -> lines_in_silence (a live run would not send that chunk at all).
"""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from src.llm_transcribe import cli
from src.llm_transcribe.audio import chunk_bounds_ms
from src.llm_transcribe.output import OutputHandler
from src.llm_transcribe.problems import find_problems
from src.llm_transcribe.replay import job_from_sidecar
from src.llm_transcribe.timestamp_utils import format_timestamp

SPEAKERS = ["Alice", "Bob", "Carol", "Dave"]


def rel(seconds: float) -> str:
    """Relative [MM:SS] timestamp as the model writes it."""
    return f"[{int(seconds) // 60:02d}:{int(seconds) % 60:02d}]"


def ab(seconds: float) -> str:
    return format_timestamp(seconds)


def attempt(text, finish_reason="stop", error=None, number=1):
    return {
        "attempt": number,
        "raw_response": text,
        "finish_reason": finish_reason,
        "usage": {"prompt_tokens": 20000, "completion_tokens": 3000},
        "cost": 0.05,
        "error": error,
        "retryable": None if error is None else True,
    }


def build_sidecar(path: Path, duration: float, chunk_minutes: int, overlap_minutes: int,
                  chunk_attempts: dict, loudness=None) -> Path:
    """Write a sidecar; chunk_attempts maps chunk index -> list of attempt dicts."""
    bounds = chunk_bounds_ms(int(duration * 1000), chunk_minutes * 60_000, overlap_minutes * 60_000)
    records = [{
        "type": "provenance",
        "tool": "llm-transcribe",
        "input_file": "meeting.flac",
        "output_file": "meeting.txt",
        "model": "gemini/gemini-4-argon",
        "effort": "low",
        "request_params": {"max_tokens": 24576, "reasoning_effort": "low"},
        "prompt_sha256": "0" * 64,
        "meeting_context": "Participants: Alice, Bob, Carol, Dave",
        "chunk_duration_minutes": chunk_minutes,
        "overlap_duration_minutes": overlap_minutes,
        "upload_format": "flac",
        "chunks": len(bounds),
        "audio_duration_seconds": duration,
        "loudness_dbfs": loudness,
    }]
    for index, (start_ms, end_ms) in enumerate(bounds):
        attempts = chunk_attempts[index]
        selected = attempts[-1]
        records.append({
            "type": "chunk",
            "chunk_index": index,
            "start_seconds": start_ms / 1000,
            "end_seconds": end_ms / 1000,
            "status": "ok" if selected["error"] is None else "failed",
            "finish_reason": selected["finish_reason"],
            "raw_text": selected["raw_response"],
            "attempts": attempts,
        })
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def lines_text(pairs):
    """[(relative seconds, speaker, text)] -> model output."""
    return "\n".join(f"{rel(t)} {s}: {x}" for t, s, x in pairs)


# --- cases -------------------------------------------------------------------------------

def case_multi_chunk_echo():
    # 10-min chunks, 1-min overlap: 0-600, 540-1140, 1080-1680
    c0 = [(10, "Alice", "Good morning, let's start."), (300, "Bob", "The release went out yesterday."),
          (560, "Carol", "We should move the deadline to Friday."), (590, "Dave", "Fine by me.")]
    # chunk 1 echoes 560/590 (relative 20/50) with drift and punctuation changes, then continues
    c1 = [(21, "Carol", "we should move the deadline to friday"), (49, "Dave", "Fine by me"),
          (55, "Alice", "Next topic is hiring."), (500, "Bob", "I'll send the summary."),
          (570, "Alice", "Any questions?")]
    c2 = [(30, "Alice", "Any questions?"), (35, "Carol", "None from me."), (400, "Dave", "Thanks, bye.")]
    expected = [
        f"{ab(10)} Alice: Good morning, let's start.", f"{ab(300)} Bob: The release went out yesterday.",
        f"{ab(560)} Carol: We should move the deadline to Friday.", f"{ab(590)} Dave: Fine by me.",
        f"{ab(595)} Alice: Next topic is hiring.", f"{ab(1040)} Bob: I'll send the summary.",
        f"{ab(1110)} Alice: Any questions?", f"{ab(1115)} Carol: None from me.", f"{ab(1480)} Dave: Thanks, bye.",
    ]
    attempts = {0: [attempt(lines_text(c0))], 1: [attempt(lines_text(c1))], 2: [attempt(lines_text(c2))]}
    return dict(duration=1680, chunk=10, overlap=1, attempts=attempts, exit=0, problems=[], expected=expected)


def case_same_second_pairs():
    pairs = []
    for i in range(29):  # 20 s ... 580 s
        t = 20 + i * 20
        pairs += [(t, SPEAKERS[i % 2], "Yeah."), (t, SPEAKERS[2 + i % 2], f"So point number {i} is done.")]
    # chunk 1 (540-1140 s) echoes the overlap lines, then adds one more
    c1 = [(t - 540, s, x) for t, s, x in pairs if t >= 540] + [(300, "Alice", "Wrapping up.")]
    attempts = {0: [attempt(lines_text(pairs))], 1: [attempt(lines_text(c1))]}
    return dict(duration=1140, chunk=10, overlap=1, attempts=attempts, exit=0, problems=[], min_pairs=29)


def _three_chunks_with_middle(middle_attempts):
    c0 = [(10, "Alice", "First part."), (590, "Bob", "End of the first part.")]
    c2 = [(30, "Carol", "Third part."), (500, "Dave", "Done.")]
    attempts = {0: [attempt(lines_text(c0))], 1: middle_attempts, 2: [attempt(lines_text(c2))]}
    expected = [f"{ab(10)} Alice: First part.", f"{ab(590)} Bob: End of the first part.",
                f"{ab(1110)} Carol: Third part.", f"{ab(1580)} Dave: Done."]
    return dict(duration=1680, chunk=10, overlap=1, attempts=attempts, exit=2,
                problems=["missing_audio", "chunk_failed"], expected=expected, missing=[(600.0, 1080.0)])


def case_failed_middle_chunk():
    timeout = "Timeout: litellm.Timeout: Write timed out. Timeout passed=600.0"
    return _three_chunks_with_middle([attempt("", finish_reason=None, error=timeout)])


def case_content_filter():
    empty = "EmptyResponseError: Empty response from LLM (finish_reason=content_filter)"
    return _three_chunks_with_middle([attempt("", finish_reason="content_filter", error=empty)])


def case_giant_lines():
    giant = " ".join(f"word{i}" for i in range(220))
    huge = " ".join(f"term{i}" for i in range(421))
    c0 = [(10, "Alice", "Hello."), (200, "Bob", giant), (580, "Carol", "Short one.")]
    c1 = [(40, "Carol", "Short one."), (100, "Dave", "Normal line."), (580, "Alice", "Also normal.")]
    c2 = [(40, "Alice", "Also normal."), (300, "Bob", huge)]
    attempts = {0: [attempt(lines_text(c0))], 1: [attempt(lines_text(c1))], 2: [attempt(lines_text(c2))]}
    return dict(duration=1680, chunk=10, overlap=1, attempts=attempts, exit=2,
                problems=["chunk_degraded", "chunk_degraded", "long_lines"], missing=[],
                long_lines=["00:03:20 (220 words)", "00:23:00 (421 words)"])


def case_single_chunk():
    lines = [(5, "Alice", "Hi all."), (5, "Bob", "Hi."), (12, "Carol", "Can you hear me?"),
             (10, "Dave", "Yes, loud and clear."), (30, "Alice", "Great, let's begin.")]
    expected = [f"{ab(t)} {s}: {x}" for t, s, x in lines]
    return dict(duration=500, chunk=10, overlap=1, attempts={0: [attempt(lines_text(lines))]},
                exit=0, problems=[], expected=expected)


def case_silent_tail():
    # 5-min chunks, 1-min overlap: 0-300, 240-540, 480-780, 720-807; speech until 505 s
    loudness = [-20.0] * 505 + [None] * 302
    c0 = [(10 + i * 30, SPEAKERS[i % 4], f"Update number {i}.") for i in range(9)] + [(290, "Alice", "Next.")]
    c1 = [(50, "Alice", "Next.")] + [(60 + i * 25, SPEAKERS[i % 4], f"More news {i}.") for i in range(9)]
    c2 = [(20, "Bob", "That's it?"), (23, "Carol", "Have a nice day.")]  # 500-503 s, then silence
    invented = [(0, "Carol", "The weather is lovely today."), (2, "Dave", "Welcome to Wednesday."),
                (3, "Alice", "Let me share my screen."), (4, "Bob", "Is this the right board?"),
                (13, "Carol", "We had more tickets here."), (17, "Dave", "Some were moved to done."),
                (34, "Alice", "Let's look at the sprint."), (62, "Bob", "I see the wrong one."),
                (81, "Carol", "There were a bunch under review.")]
    attempts = {0: [attempt(lines_text(c0))], 1: [attempt(lines_text(c1))], 2: [attempt(lines_text(c2))],
                3: [attempt(lines_text(invented))]}
    return dict(duration=807, chunk=5, overlap=1, attempts=attempts, exit=2, problems=["lines_in_silence"],
                loudness=loudness, in_silence=9)


CASES = {
    "multi_chunk_echo": case_multi_chunk_echo,
    "same_second_pairs": case_same_second_pairs,
    "failed_middle_chunk": case_failed_middle_chunk,
    "content_filter": case_content_filter,
    "giant_lines": case_giant_lines,
    "single_chunk": case_single_chunk,
    "silent_tail": case_silent_tail,
}


def build(name, directory):
    spec = CASES[name]()
    spec["name"] = name
    spec["sidecar"] = build_sidecar(directory / f"{name}.raw.jsonl", spec["duration"], spec["chunk"],
                                    spec["overlap"], spec["attempts"], spec.get("loudness"))
    return spec


@pytest.fixture(params=sorted(CASES))
def case(request, temp_dir):
    return build(request.param, temp_dir)


def replay(spec):
    job, _ = job_from_sidecar(spec["sidecar"], Path("/dev/null"))
    lines, merge_stats = OutputHandler().merge_results(job)
    return job, lines, merge_stats


def test_replay_transcript(case):
    _, lines, _ = replay(case)
    if "expected" in case:
        assert [str(line) for line in lines] == case["expected"]
    if "min_pairs" in case:
        pairs = sum(1 for a, b in zip(lines, lines[1:]) if int(a.timestamp) == int(b.timestamp))
        assert pairs >= case["min_pairs"]


def test_replay_problems(case):
    job, lines, merge_stats = replay(case)
    problems = find_problems(job, lines, merge_stats)
    assert [p["code"] for p in problems] == case["problems"]
    if "missing" in case:
        assert job.missing_ranges() == case["missing"]
    if "long_lines" in case:
        detail = next(p["detail"] for p in problems if p["code"] == "long_lines")
        for item in case["long_lines"]:
            assert item in detail
    if "in_silence" in case:
        detail = next(p["detail"] for p in problems if p["code"] == "lines_in_silence")
        assert detail.startswith(f"{case['in_silence']} lines in silent audio")


def test_from_sidecar_cli(case, temp_dir):
    out = temp_dir / f"{case['name']}.txt"
    result = CliRunner().invoke(cli.app, ["--from-sidecar", str(case["sidecar"]), "-o", str(out)])
    assert result.exit_code == case["exit"], result.stderr
    _, lines, _ = replay(case)
    assert out.read_text(encoding="utf-8") == "\n".join(str(line) for line in lines)


def test_silent_tail_chunk_would_not_be_sent(temp_dir):
    job, _ = job_from_sidecar(build("silent_tail", temp_dir)["sidecar"], Path("/dev/null"))
    assert job.silence_map().is_silent(720, 807)
    assert not job.silence_map().is_silent(480, 780)


def test_same_second_pairs_all_survive(temp_dir):
    _, lines, _ = replay(build("same_second_pairs", temp_dir))
    assert sum(1 for line in lines if line.text == "Yeah.") == 29
    assert len(lines) == 59
