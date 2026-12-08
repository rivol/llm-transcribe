"""Tests for the overlap merge (deduplication) of chunk results."""

from src.llm_transcribe.models import Config, TranscriptionJob, TranscriptionLine, TranscriptionResult
from src.llm_transcribe.output import OutputHandler, merge_chunk_lines


def L(ts, speaker, text):
    return TranscriptionLine(timestamp=ts, speaker=speaker, text=text)


def make_job(temp_dir, *chunk_lines):
    input_file = temp_dir / "in.mp3"
    input_file.touch()
    results = [
        TranscriptionResult(chunk_index=i, lines=lines, raw_response="", model_used="m", processing_time_seconds=0.0)
        for i, lines in enumerate(chunk_lines)
    ]
    return TranscriptionJob(
        input_file=input_file,
        output_file=temp_dir / "out.txt",
        model="m",
        config=Config(chunk_duration_minutes=10, overlap_duration_minutes=1),
        results=results,
    )


def merged(temp_dir, *chunk_lines):
    return OutputHandler().deduplicate_overlapping_content(make_job(temp_dir, *chunk_lines))


class TestWithinChunkKeepsEverything:
    def test_equal_timestamps_kept(self, temp_dir):
        """Backchannel + reply in the same second must both survive."""
        lines = [
            L(1516, "Speaker 2", "Yeah, that"),
            L(1516, "Carol", "When I check the logs it looks fine."),
            L(1531, "Speaker 2", "Okay."),
        ]
        assert merged(temp_dir, lines) == [
            "[00:25:16] Speaker 2: Yeah, that",
            "[00:25:16] Carol: When I check the logs it looks fine.",
            "[00:25:31] Speaker 2: Okay.",
        ]

    def test_out_of_order_timestamps_kept_in_model_order(self, temp_dir):
        lines = [
            L(100, "A", "one"),
            L(105, "B", "two"),
            L(103, "A", "three"),
            L(110, "B", "four"),
        ]
        assert merged(temp_dir, lines) == [
            "[00:01:40] A: one",
            "[00:01:45] B: two",
            "[00:01:43] A: three",
            "[00:01:50] B: four",
        ]

    def test_single_chunk_line_count_preserved(self, temp_dir):
        """Single chunk, no overlap: written lines == parsed lines."""
        lines = [L(i * 5 // 2, "A" if i % 2 else "B", f"line {i}") for i in range(76)]
        assert len(merged(temp_dir, lines)) == 76

    def test_bad_timestamp_does_not_delete_following_lines(self, temp_dir):
        lines = [L(10, "A", "start"), L(590, "B", "garbled late timestamp"), L(20, "A", "next"), L(30, "B", "more")]
        assert len(merged(temp_dir, lines)) == 4

    def test_repeated_short_lines_in_body_kept(self, temp_dir):
        lines = [L(100, "A", "Yeah."), L(101, "A", "Yeah."), L(102, "B", "Yeah.")]
        assert len(merged(temp_dir, lines)) == 3


class TestOverlapEcho:
    def test_echo_removed(self, temp_dir):
        chunk0 = [L(500, "A", "Earlier"), L(560, "A", "We should ship it."), L(590, "B", "Agreed, let's do that.")]
        chunk1 = [
            L(560, "A", "We should ship it."),
            L(590, "B", "Agreed, let's do that."),
            L(595, "A", "Next topic."),
            L(700, "B", "Fine."),
        ]
        assert merged(temp_dir, chunk0, chunk1) == [
            "[00:08:20] A: Earlier",
            "[00:09:20] A: We should ship it.",
            "[00:09:50] B: Agreed, let's do that.",
            "[00:09:55] A: Next topic.",
            "[00:11:40] B: Fine.",
        ]

    def test_echo_with_punctuation_case_and_time_drift_removed(self, temp_dir):
        chunk0 = [L(560, "Alice", "So the plan is to migrate everything next week."), L(590, "Bob", "OK.")]
        chunk1 = [
            L(563, "Alice", "so the plan is to migrate everything next week"),
            L(588, "Bob", "Ok"),
            L(600, "Alice", "New content."),
        ]
        out = merged(temp_dir, chunk0, chunk1)
        assert out == [
            "[00:09:20] Alice: So the plan is to migrate everything next week.",
            "[00:09:50] Bob: OK.",
            "[00:10:00] Alice: New content.",
        ]

    def test_fuzzy_echo_of_long_line_removed(self, temp_dir):
        chunk0 = [L(570, "A", "The quarterly results show significant growth in three areas")]
        chunk1 = [L(570, "A", "The quarterly results show a significant growth in three areas"), L(600, "B", "Which?")]
        assert len(merged(temp_dir, chunk0, chunk1)) == 2

    def test_echo_with_relabelled_speaker_on_long_line_removed(self, temp_dir):
        chunk0 = [L(570, "Speaker 1", "I think we need to look at the build pipeline again")]
        chunk1 = [L(570, "Carol", "I think we need to look at the build pipeline again"), L(600, "B", "Sure.")]
        assert len(merged(temp_dir, chunk0, chunk1)) == 2

    def test_genuine_backchannel_after_echo_kept(self, temp_dir):
        """Each previous line absorbs one echo; a new 'Yeah.' by someone else survives."""
        chunk0 = [L(580, "Carol", "Yeah.")]
        chunk1 = [L(580, "Carol", "Yeah."), L(581, "Bob", "Yeah."), L(582, "Carol", "Yeah.")]
        assert merged(temp_dir, chunk0, chunk1) == [
            "[00:09:40] Carol: Yeah.",
            "[00:09:41] Bob: Yeah.",
            "[00:09:42] Carol: Yeah.",
        ]

    def test_new_line_with_same_timestamp_as_last_context_kept(self, temp_dir):
        chunk0 = [L(590, "A", "Yeah, that")]
        chunk1 = [L(590, "A", "Yeah, that"), L(590, "B", "When I check the logs it works.")]
        assert merged(temp_dir, chunk0, chunk1) == [
            "[00:09:50] A: Yeah, that",
            "[00:09:50] B: When I check the logs it works.",
        ]

    def test_retranscribed_overlap_without_echo_dropped(self, temp_dir):
        """Chunk N re-transcribes audio chunk N-1 already covered, in different words."""
        chunk0 = [L(545, "A", "First thing in overlap"), L(590, "B", "Last thing before boundary")]
        chunk1 = [L(546, "A", "First item in the overlap here"), L(591, "B", "Last thing before boundary"), L(620, "A", "New")]
        assert merged(temp_dir, chunk0, chunk1) == [
            "[00:09:05] A: First thing in overlap",
            "[00:09:50] B: Last thing before boundary",
            "[00:10:20] A: New",
        ]

    def test_previous_chunk_failed_keeps_all(self, temp_dir):
        chunk1 = [L(545, "A", "x"), L(550, "B", "y")]
        assert len(merged(temp_dir, [L(10, "A", "start")], [], chunk1)) == 3

    def test_previous_chunk_truncated_keeps_overlap_lines(self, temp_dir):
        """Chunk 0 stopped at 8:00; chunk 1 lines in 9:00-10:00 are new content."""
        chunk0 = [L(10, "A", "start"), L(480, "B", "cut off here")]
        chunk1 = [L(545, "A", "x"), L(560, "B", "y")]
        assert len(merged(temp_dir, chunk0, chunk1)) == 4

    def test_merge_stats(self):
        prev = [L(580, "A", "Hello there friend"), L(590, "B", "Hi")]
        cur = [L(540, "C", "something re-transcribed"), L(580, "A", "Hello there friend"), L(590, "B", "Hi"), L(600, "A", "new")]
        kept, stats = merge_chunk_lines(prev, cur)
        assert [line.text for line in kept] == ["new"]
        assert (stats.input_lines, stats.kept, stats.echo_dropped, stats.covered_dropped) == (4, 1, 2, 1)


class TestBadTimestampsThroughMerge:
    def test_absolute_timestamps_chunk_survives_merge(self, temp_dir):
        """A chunk at 45:00 emitting absolute [45:10].. must not be deleted as 'covered'."""
        from src.llm_transcribe.llm_client import parse_transcript_text

        prev_text = "\n".join(f"[{m:02d}:{s:02d}] A: previous {m}:{s}" for m in range(9, 10) for s in range(0, 60, 5))
        prev, _ = parse_transcript_text(prev_text, 2160.0, 600.0)  # chunk 4: 36:00-46:00
        cur_text = "\n".join(f"[{45 + i // 6}:{(i % 6) * 10:02d}] B: absolute line {i}" for i in range(20))
        cur, stats = parse_transcript_text(cur_text, 2700.0, 600.0)  # chunk 5: 45:00-55:00
        assert stats.absolute_timestamp == 20 and stats.bad_timestamp == 0
        assert cur[0].timestamp == 2700.0 and cur[-1].timestamp == 2700.0 + 190
        kept, mstats = merge_chunk_lines(prev, cur)
        # Before: every line got the chunk start time and all 20 were dropped as covered.
        # Now only the 5 lines re-transcribing audio before the previous chunk's last line go.
        assert mstats.covered_dropped == 5
        assert len(kept) == 15
        assert min(ln.timestamp for ln in kept) >= 2750

    def test_guessed_timestamps_never_covered_dropped(self):
        prev = [L(560, "A", "a"), L(590, "B", "b")]
        cur = [
            TranscriptionLine(timestamp=540, speaker="C", text="garbled one", timestamp_guessed=True),
            TranscriptionLine(timestamp=540, speaker="C", text="garbled two", timestamp_guessed=True),
            L(600, "A", "new"),
        ]
        kept, stats = merge_chunk_lines(prev, cur)
        assert [ln.text for ln in kept] == ["garbled one", "garbled two", "new"]
        assert stats.covered_dropped == 0

    def test_stray_late_timestamp_does_not_eat_next_overlap(self):
        """Prev chunk stopped at 8:20 but one line carries a stray 9:58."""
        prev = [L(400, "A", "a"), L(598, "B", "stray late"), L(500, "A", "really the last line")]
        cur = [L(545 + i * 5, "C", f"overlap {i}") for i in range(7)]
        kept, stats = merge_chunk_lines(prev, cur)
        assert len(kept) == 7
        assert stats.covered_dropped == 0

    def test_prev_last_ignores_guessed_last_line(self):
        prev = [L(500, "A", "a"), TranscriptionLine(timestamp=599, speaker="B", text="?", timestamp_guessed=True)]
        cur = [L(545, "C", "overlap"), L(560, "C", "more")]
        kept, _ = merge_chunk_lines(prev, cur)
        assert len(kept) == 2
