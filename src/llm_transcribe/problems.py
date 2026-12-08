"""Run-level problems: everything that makes a transcript not clean (exit code 2).

Each problem is ``{"code": ..., "detail": ...}`` (plus ``chunk_index`` where it applies):

- ``missing_audio``: time ranges no chunk transcribed (failed, truncated or degraded chunks).
- ``chunk_failed`` / ``chunk_truncated`` / ``chunk_degraded``: a chunk that did not end ``ok``
  after retries (degraded: e.g. partial output with finish_reason=content_filter, >10% unparsed
  lines, a repetition loop or giant lines).
- ``tail_gap``: a non-final chunk's last line is > 90 s before its end and that audio is not silent
  (the model stopped early).
- ``lines_dropped``: more than a couple of lines dropped by the parser or as "covered" overlap.
- ``long_lines``: lines over 150 words (coarse timestamps; the model ignored the per-line rule).
- ``repetition``: a repetition loop in the merged transcript.
- ``lines_in_silence``: lines starting inside >= 20 s of locally measured silence (likely invented).
"""

from typing import List, Optional

from . import defaults
from .models import TranscriptionJob, TranscriptionLine
from .quality import find_long_lines, find_repetition
from .silence import SilenceMap
from .timestamp_utils import format_timestamp

LINES_DROPPED_MAX = 2


def _t(seconds: float) -> str:
    return format_timestamp(seconds).strip("[]")


def find_problems(job: TranscriptionJob, merged_lines: List[TranscriptionLine], merge_stats) -> List[dict]:
    problems: List[dict] = []
    silence: Optional[SilenceMap] = job.silence_map()

    missing = job.missing_ranges()
    if missing:
        problems.append({"code": "missing_audio", "detail": ", ".join(f"{_t(a)}-{_t(b)}" for a, b in missing)})

    results = sorted(job.results, key=lambda r: r.chunk_index)
    chunk_ends = {c.chunk_index: c.end_time_seconds for c in job.chunks}
    last_index = max(chunk_ends) if chunk_ends else (results[-1].chunk_index if results else 0)
    for result in results:
        if result.status in ("failed", "truncated", "degraded"):
            problems.append({
                "code": f"chunk_{result.status}",
                "chunk_index": result.chunk_index,
                "detail": "; ".join(result.problems) or result.status,
            })
        if result.status != "ok" or result.chunk_index == last_index:
            continue
        end = chunk_ends.get(result.chunk_index, result.chunk_end_seconds)
        timed = [line.timestamp for line in result.lines if not line.timestamp_guessed]
        if end is None or not timed:
            continue
        last = timed[-1]
        if end - last <= defaults.TAIL_GAP_WARN_SECONDS:
            continue
        if silence is not None and silence.is_silent(last + defaults.TAIL_SILENCE_SKIP_SECONDS, end):
            continue
        problems.append({
            "code": "tail_gap",
            "chunk_index": result.chunk_index,
            "detail": f"last line at {_t(last)}, {end - last:.0f}s before chunk end {_t(end)}"
            + ("" if silence is not None else " (no loudness data to check for silence)"),
        })

    parser_dropped = sum(r.parse_stats.dropped for r in results if r.parse_stats)
    covered_dropped = sum(m.covered_dropped for m in merge_stats)
    if parser_dropped + covered_dropped > LINES_DROPPED_MAX:
        problems.append({
            "code": "lines_dropped",
            "detail": f"{parser_dropped} dropped by the parser, {covered_dropped} as covered overlap",
        })

    long_lines = find_long_lines(merged_lines)
    if long_lines:
        problems.append({"code": "long_lines", "detail": ", ".join(long_lines[:5])
                         + (f" (+{len(long_lines) - 5} more)" if len(long_lines) > 5 else "")})
    repetition = find_repetition(merged_lines)
    if repetition:
        problems.append({"code": "repetition", "detail": repetition})

    if silence is not None:
        in_silence = silence.lines_in_silence([line.timestamp for line in merged_lines])
        if in_silence:
            problems.append({
                "code": "lines_in_silence",
                "detail": f"{len(in_silence)} lines in silent audio, e.g. "
                + ", ".join(_t(ts) for ts in in_silence[:5]),
            })
    return problems
