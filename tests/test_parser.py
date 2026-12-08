"""Tests for the lenient transcript parser."""

import pytest

from src.llm_transcribe.llm_client import parse_transcript_text


def parse(text, start=0.0, duration=600.0):
    return parse_transcript_text(text, start, duration)


class TestTimestampFormats:
    @pytest.mark.parametrize(
        "line, expected_rel",
        [
            ("[05:37] Speaker 1: Hello", 337),
            ("[5:37] Speaker 1: Hello", 337),
            ("[00:05:37] Speaker 1: Hello", 337),
            ("[0:05:37] Speaker 1: Hello", 337),
        ],
    )
    def test_formats(self, line, expected_rel):
        lines, stats = parse(line, start=540.0)
        assert len(lines) == 1
        assert lines[0].timestamp == 540.0 + expected_rel
        assert lines[0].speaker == "Speaker 1"
        assert lines[0].text == "Hello"
        assert stats.dropped == 0

    def test_strict_counts_as_parsed(self):
        _, stats = parse("[05:37] Speaker 1: Hello\n[5:40] Speaker 2: Hi")
        assert (stats.total, stats.parsed, stats.salvaged) == (2, 2, 0)

    def test_hh_mm_ss_counts_as_salvaged(self):
        _, stats = parse("[00:05:37] Speaker 1: Hello")
        assert (stats.parsed, stats.salvaged) == (0, 1)

    def test_missing_closing_bracket(self):
        """Seen in real model output: '[MM:SS:' instead of '[MM:SS]' (such lines used to be dropped)."""
        text = (
            "[05:33] Speaker 2: Yes.\n"
            "[05:37: Speaker 1: So, well, the thing is...\n"
            "[05:40: Speaker 1: Have you seen the new login page yet?\n"
            "[05:48: Speaker 1: The design team showed me something last summer, is that the same one?"
        )
        lines, stats = parse(text)
        assert [ln.timestamp for ln in lines] == [333, 337, 340, 348]
        assert [ln.speaker for ln in lines] == ["Speaker 2", "Speaker 1", "Speaker 1", "Speaker 1"]
        assert lines[1].text == "So, well, the thing is..."
        assert lines[3].text == "The design team showed me something last summer, is that the same one?"
        assert (stats.parsed, stats.salvaged, stats.dropped) == (1, 3, 0)
        assert stats.unparsed_ratio == 0.0

    def test_closing_bracket_missing_with_space(self):
        lines, _ = parse("[05:37 Speaker 1: Hello")
        assert (lines[0].timestamp, lines[0].speaker, lines[0].text) == (337, "Speaker 1", "Hello")

    @pytest.mark.parametrize(
        "line",
        [
            "**[05:37] Speaker 1:** Hello",
            "[05:37] **Speaker 1:** Hello",
            "[05:37] **Speaker 1**: Hello",
            "- [05:37] Speaker 1: Hello",
            "[05:37]: Speaker 1: Hello",
        ],
    )
    def test_markdown_variants(self, line):
        lines, stats = parse(line)
        assert (lines[0].timestamp, lines[0].speaker, lines[0].text) == (337, "Speaker 1", "Hello")
        assert stats.salvaged == 1

    def test_code_fences_ignored(self):
        lines, stats = parse("```\n[00:01] A: hi\n```")
        assert len(lines) == 1
        assert stats.total == 1


class TestRangeCheck:
    def test_out_of_range_timestamp_uses_previous_time(self):
        text = "[01:00] A: one\n[59:10] B: garbled\n[01:10] A: three"
        lines, stats = parse(text, start=540.0, duration=600.0)
        assert [ln.timestamp for ln in lines] == [600.0, 600.0, 610.0]
        assert stats.bad_timestamp == 1
        assert stats.salvaged == 1

    def test_absolute_timestamp_in_late_chunk_is_accepted(self):
        """Chunk starting at 45:00: [52:10] is out of the relative range, but valid as absolute."""
        lines, stats = parse("[02:00] A: ok\n[52:10] B: absolute", start=2700.0)
        assert lines[1].timestamp == 3130.0
        assert stats.absolute_timestamp == 1 and stats.bad_timestamp == 0

    def test_slack_beyond_chunk_end_allowed(self):
        lines, stats = parse("[10:20] A: just past the end", duration=600.0)
        assert lines[0].timestamp == 620.0
        assert stats.bad_timestamp == 0

    def test_invalid_seconds_garbled(self):
        lines, stats = parse("[01:00] A: x\n[01:75] B: y")
        assert lines[1].timestamp == 60.0
        assert stats.bad_timestamp == 1

    def test_first_line_bad_uses_chunk_start(self):
        lines, _ = parse("[99:99] A: x", start=1080.0)
        assert lines[0].timestamp == 1080.0

    def test_no_duration_means_no_upper_bound(self):
        lines, stats = parse_transcript_text("[59:10] A: x", 0.0)
        assert lines[0].timestamp == 3550.0
        assert stats.bad_timestamp == 0


class TestContinuationAndSpeakers:
    def test_untimed_line_appended_to_previous(self):
        text = "[00:10] A: First part\nsecond part\n[00:20] B: Next"
        lines, stats = parse(text)
        assert [ln.text for ln in lines] == ["First part second part", "Next"]
        assert stats.continuation == 1

    def test_speaker_line_with_text_on_next_line(self):
        lines, stats = parse("[00:10] Speaker 1:\nThe actual words.")
        assert len(lines) == 1
        assert (lines[0].speaker, lines[0].text) == ("Speaker 1", "The actual words.")
        assert stats.dropped == 0

    def test_speaker_line_without_text_dropped(self):
        lines, stats = parse("[00:10] Speaker 1:\n[00:12] Speaker 2: hi")
        assert len(lines) == 1
        assert stats.dropped == 1

    def test_untimed_first_line_dropped(self):
        lines, stats = parse("Here is the transcription:\n[00:01] A: hi")
        assert len(lines) == 1
        assert stats.dropped == 1

    def test_long_speaker_prefix_treated_as_text(self):
        line = "[00:10] And then what I told the whole team in the meeting yesterday was this: ship it"
        lines, _ = parse(line)
        assert lines[0].speaker == "Unknown"
        assert lines[0].text.startswith("And then what I told")

    def test_speaker_over_40_chars_treated_as_text(self):
        lines, _ = parse("[00:10] Aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa: hi")
        assert lines[0].speaker == "Unknown"

    def test_time_in_text_not_a_speaker(self):
        lines, _ = parse("[00:10] The meeting is at 12:30 today")
        assert lines[0].speaker == "Unknown"
        assert lines[0].text == "The meeting is at 12:30 today"

    def test_colon_in_text_after_speaker(self):
        lines, _ = parse("[00:10] Alice: Note: the time is 12:30")
        assert (lines[0].speaker, lines[0].text) == ("Alice", "Note: the time is 12:30")

    def test_speaker_with_parenthetical_role(self):
        lines, _ = parse("[00:10] Carol (Finance): hello")
        assert lines[0].speaker == "Carol (Finance)"

    def test_unparsed_ratio(self):
        text = "\n".join(["[00:01] A: x"] * 8 + ["junk continuation", "[99:00] B: bad"])
        _, stats = parse(text)
        assert stats.total == 10
        assert stats.unparsed_ratio == pytest.approx(0.2)


class TestExtraFormats:
    @pytest.mark.parametrize(
        "line, expected",
        [
            ("[05:37 - 05:45] Speaker 1: Hello", 337.0),
            ("[05:37-05:45] Speaker 1: Hello", 337.0),
            ("[00:05:37 – 00:05:45] Speaker 1: Hello", 337.0),
            ("(05:37) Speaker 1: Hello", 337.0),
            ("[00:05:37.250] Speaker 1: Hello", 337.25),
            ("[05:37.5] Speaker 1: Hello", 337.5),
            ("[00:05:37,250] Speaker 1: Hello", 337.25),
        ],
    )
    def test_formats(self, line, expected):
        lines, stats = parse(line)
        assert (lines[0].timestamp, lines[0].speaker, lines[0].text) == (expected, "Speaker 1", "Hello")
        assert stats.salvaged == 1 and stats.continuation == 0

    def test_millisecond_timestamp_formats_without_fraction(self):
        lines, _ = parse("[00:05:37.250] A: x")
        assert str(lines[0]) == "[00:05:37] A: x"


class TestAbsoluteTimestamps:
    def test_absolute_in_late_chunk_accepted(self):
        lines, stats = parse("[45:10] A: x\n[45:40] B: y", start=2700.0)
        assert [ln.timestamp for ln in lines] == [2710.0, 2740.0]
        assert stats.absolute_timestamp == 2 and stats.bad_timestamp == 0
        assert stats.salvaged == 2 and stats.unparsed_ratio == 0.0
        assert not any(ln.timestamp_guessed for ln in lines)

    def test_out_of_range_both_ways_still_guessed(self):
        lines, stats = parse("[01:00] A: x\n[59:10] B: y", start=540.0)
        assert lines[1].timestamp_guessed and stats.bad_timestamp == 1

    def test_first_chunk_never_absolute(self):
        _, stats = parse("[11:00] A: x", start=0.0)
        assert stats.bad_timestamp == 1 and stats.absolute_timestamp == 0
